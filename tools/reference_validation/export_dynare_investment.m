% Octave. Reference responses to the two single, specified innovations.
if isempty(which('dynare'))
    addpath(getenv('DYNARE_MATLAB'));
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
filename = 'a4_inversion_occbin.mod';
source = fullfile(root, 'curso', 'modelos', filename);
dest = fullfile(root, 'tests', 'fixtures', 'dynare_irf', 'occbin_investment.json');
start_dir = pwd;
scratch = tempname();
mkdir(scratch);
unwind_protect
    cd(scratch)
    copyfile(source, filename);
    ref = struct('source_sha256', hash('sha256', fileread(filename)), ...
                 'dynare_version', dynare_version, 'octave_version', OCTAVE_VERSION);
    for scenario = {'default','equipment'}
        if strcmp(scenario{1}, 'equipment')
            dynare(filename, 'noclearall', 'nolog', '-DCHOQUE_EQUIPO=1');
            assert(isequal(oo_.occbin.simul.regime_history.regimestart, [1 4]))
        else
            dynare(filename, 'noclearall', 'nolog');
            assert(all(oo_.occbin.simul.regime_history.regime == 0))
        end
        res = oo_.occbin.simul;
        assert(~res.error_flag && isequal(size(res.piecewise),[160,8]))
        ref.variables = M_.endo_names;
        ref.(scenario{1}) = struct('piecewise', res.piecewise, 'linear', res.linear, ...
                                   'regimes', res.regime_history);
    end
    fid = fopen(dest, 'w');
    assert(fid >= 0)
    fprintf(fid, '%s\n', jsonencode(ref));
    fclose(fid);
unwind_protect_cleanup
    cd(start_dir)
    rmdir(scratch, 's')
end_unwind_protect
