% Octave only. Run with a trusted Dynare installation and trusted stock models.
% Set DYNARE_MATLAB to the folder containing dynare.m if it is not on the path.
if isempty(which('dynare'))
    addpath(getenv('DYNARE_MATLAB'));
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
fixtures = fullfile(root, 'tests', 'fixtures', 'dynare_irf');
start_dir = pwd;
scratch = tempname();
mkdir(scratch);
unwind_protect
    cd(scratch)
    for basename = {'stock_begin', 'stock_end'}
        filename = [basename{1} '.mod'];
        copyfile(fullfile(fixtures, filename), filename);
        dynare(filename, 'noclearall', 'nolog');
        assert(options_.order == 1 && options_.irf == 4)
        assert(isequal(M_.exo_names, {'e'}))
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
        assert(max(abs(ref.irfs.k - [1 .9 .81 .729])) < 1e-12)
        assert(max(abs(ref.irfs.y - [0 1 .9 .81])) < 1e-12)
        fid = fopen(fullfile(fixtures, [basename{1} '.json']), 'w');
        assert(fid >= 0)
        fprintf(fid, '%s\n', jsonencode(ref));
        fclose(fid);
    end
unwind_protect_cleanup
    cd(start_dir)
    rmdir(scratch, 's')
end_unwind_protect
