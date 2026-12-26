% Octave. Only the bundled and reviewed Dynare model runs in this directory.
if isempty(which('dynare'))
    addpath(getenv('DYNARE_MATLAB'));
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
filename = 'tagged_growth.mod';
source = fullfile(root, 'puremacro', 'dsge', '_references', filename);
dest = fullfile(root, 'tests', 'fixtures', 'dynare_irf');
start_dir = pwd;
scratch = tempname();
mkdir(scratch);
unwind_protect
    cd(scratch)
    copyfile(source, filename);
    dynare(filename, 'noclearall', 'nolog');
    assert(options_.order == 1 && options_.irf == 8 && options_.periods == 0)
    assert(isequal(M_.exo_names, {'e'}))
    assert(isequal(M_.endo_names(:), {'y';'c';'k';'a'}))
    ref = struct('format', 'puremacro.dynare.irf.v1', ...
                 'dynare_version', dynare_version, ...
                 'source_sha256', hash('sha256', fileread(filename)), ...
                 'order', options_.order, 'impact', 0, 'periods', options_.irf, ...
                 'shock', M_.exo_names{1}, 'shock_size', sqrt(M_.Sigma_e(1,1)));
    for j = 1:numel(M_.endo_names)
        name = M_.endo_names{j};
        ref.steady_state.(name) = oo_.steady_state(j);
        ref.irfs.(name) = oo_.irfs.([name '_e'])(:)';
    end
    % At the steady state the static and dynamic residuals both vanish.
    % Re-evaluate the static model at the file's initial guess to distinguish them.
    raw = tagged_growth.static_resid([.6; .4; .2; 0], 0, M_.params);
    assert(abs(raw(2)-.0119) < 1e-14)
    control = struct('source_sha256', ref.source_sha256, 'octave_version', OCTAVE_VERSION, ...
                     'dynare_version', dynare_version, 'initial_residuals', raw(:)');
    for item = {'tagged_growth', 'tagged_growth_check'}
        payload = ref;
        if strcmp(item{1}, 'tagged_growth_check')
            payload = control;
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
