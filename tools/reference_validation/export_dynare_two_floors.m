% Run the same two-constraint file with three sets of macro definitions.
% DYNARE_MATLAB=/path/to/dynare/matlab octave-cli -qf tools/reference_validation/export_dynare_two_floors.m
if isempty(which('dynare'))
    addpath(getenv('DYNARE_MATLAB'));
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
filename = 'two_floors.mod';
source = fullfile(root, 'puremacro', 'dsge', '_references', filename);
dest = fullfile(root, 'tests', 'fixtures', 'dynare_irf', 'occbin_two_floors.json');
start_dir = pwd;
scratch = tempname();
mkdir(scratch);
unwind_protect
    cd(scratch)
    copyfile(source, filename);
    ref = struct('source_sha256', hash('sha256', fileread(filename)), ...
                 'dynare_version', dynare_version, 'octave_version', OCTAVE_VERSION);
    for example = {'default', 'room', 'dated'}
        if strcmp(example{1}, 'room')
            dynare(filename, 'noclearall', 'nolog', '-DRATE_ROOM=1');
            assert(isequal(oo_.occbin.simul.regime_history.regime1, 0))
            assert(isequal(oo_.occbin.simul.regime_history.regimestart2, [1 2]))
        elseif strcmp(example{1}, 'dated')
            dynare(filename, 'noclearall', 'nolog', '-DDATED=1');
            assert(length(oo_.occbin.simul.regime_history) == 7)
            assert(isequal(oo_.occbin.simul.shocks_sequence(3,:), [.035 -.02]))
        else
            dynare(filename, 'noclearall', 'nolog');
            assert(isequal(oo_.occbin.simul.regime_history.regimestart1, [1 6]))
            assert(isequal(oo_.occbin.simul.regime_history.regimestart2, [1 4]))
        end
        solved = oo_.occbin.simul;
        assert(~solved.error_flag && isequal(size(solved.piecewise),[40,8]))
        ref.variables = M_.endo_names;
        ref.(example{1}) = struct('piecewise', solved.piecewise, 'linear', solved.linear, ...
                                  'shocks', solved.shocks_sequence, 'regimes', solved.regime_history);
    end
    fid = fopen(dest, 'w');
    assert(fid >= 0)
    fprintf(fid, '%s\n', jsonencode(ref));
    fclose(fid);
unwind_protect_cleanup
    cd(start_dir)
    rmdir(scratch, 's')
end_unwind_protect
