% Octave only. Run on the bundled model with a trusted local Dynare.
% DYNARE_MATLAB points at the directory containing dynare.m.
if isempty(which('dynare'))
    addpath(getenv('DYNARE_MATLAB'));
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
source = fullfile(root, 'puremacro', 'dsge', '_references', 'nk_policy.mod');
dest = fullfile(root, 'tests', 'fixtures', 'dynare_irf');
start_dir = pwd;
scratch = tempname();
mkdir(scratch);
unwind_protect
    cd(scratch)
    filename = 'nk_policy.mod';
    copyfile(source, filename);
    dynare(filename, 'noclearall', 'nolog');
    assert(options_.order == 1 && options_.irf == 8 && options_.periods == 0)
    assert(isequal(M_.exo_names, {'eps'}))
    assert(numel(oo_.dr.eigval) == 3 && sum(abs(oo_.dr.eigval) > 1) == 2)
    ref = struct('format', 'puremacro.dynare.irf.v1', ...
                 'dynare_version', dynare_version, ...
                 'source_sha256', hash('sha256', fileread(filename)), ...
                 'order', options_.order, 'impact', 0, 'periods', options_.irf, ...
                 'shock', M_.exo_names{1}, 'shock_size', sqrt(M_.Sigma_e(1,1)));
    for j = 1:numel(M_.endo_names)
        name = M_.endo_names{j};
        ref.steady_state.(name) = oo_.steady_state(j);
        ref.irfs.(name) = oo_.irfs.([name '_' ref.shock])(:)';
    end
    diagnostic = struct('source_sha256', ref.source_sha256, ...
                        'dynare_version', dynare_version, 'octave_version', OCTAVE_VERSION, ...
                        'real', real(oo_.dr.eigval(:))', 'imag', imag(oo_.dr.eigval(:))');
    for j = 1:numel(M_.param_names)
        diagnostic.parameters.(M_.param_names{j}) = M_.params(j);
    end
    assert(abs(diagnostic.parameters.beta - 1/1.01) < 1e-13)
    for item = {'nk_policy', 'nk_policy_check'}
        payload = ref;
        if strcmp(item{1}, 'nk_policy_check')
            payload = diagnostic;
        end
        fid = fopen(fullfile(dest, [item{1} '.json']), 'w');
        assert(fid >= 0)
        fprintf(fid, '%s\n', jsonencode(payload));
        fclose(fid);
    end
unwind_protect_cleanup
    cd(start_dir)
    rmdir(scratch, 's')
end_unwind_protect
