function export_dynare_octave(fixture_dir, output_dir)
% Run trusted standalone models at orders 2 and 3 in Dynare on GNU Octave.
% Add the folder containing dynare.m to the path before calling. Pass a
% directory of .mod / _innovations.csv pairs and a NEW output directory.
% Use validate_dynare.freeze to normalize results for replay_dynare.
if isempty(which('dynare'))
    error('Add the Dynare matlab directory to the Octave path first')
end
fixture_dir = canonicalize_file_name(fixture_dir);
if isempty(fixture_dir) || ~isfolder(fixture_dir)
    error('Expected an existing fixture directory')
end
models = dir(fullfile(fixture_dir, '*.mod'));
if isempty(models)
    error('Expected at least one .mod file')
end
if exist(output_dir, 'file') || exist(output_dir, 'dir')
    error('Choose a new output directory to preserve existing exports')
end
[ok, message] = mkdir(output_dir);
if ~ok || ~isempty(message)
    error('Could not create a new output directory: %s', message)
end
output_dir = canonicalize_file_name(output_dir);
start_dir = pwd;
restore_dir = onCleanup(@() cd(start_dir));
[~, run_id] = fileparts(tempname(output_dir));
completed = {};
for m = 1:numel(models)
    [~, name] = fileparts(models(m).name);
    if isempty(regexp(name, '^[a-zA-Z][a-zA-Z0-9_]*$', 'once'))
        error('Use model names starting with a letter and containing letters, digits and underscores')
    end
    source = fileread(fullfile(fixture_dir, [name '.mod']));
    innovations = dlmread(fullfile(fixture_dir, [name '_innovations.csv']), ',');
    if rows(innovations) ~= 2500 || ~all(isfinite(innovations(:)))
        error('Expected 2500 finite innovation rows for %s', name)
    end
    for ord = 2:3
        token = sprintf('%s_order%d', name, ord);
        work = fullfile(output_dir, token);
        mkdir(work);
        cd(work)
        fid = fopen([token '.mod'], 'w');
        assert(fid >= 0);
        fprintf(fid, '%s\nstoch_simul(order=%d,pruning,irf=0,nograph,noprint,nomoments,nocorr);\n', source, ord);
        fclose(fid);
        dynare([token '.mod'], 'noclearall', 'nolog');
        result = load(fullfile(work,token,'Output',[token '_results.mat']), 'M_', 'oo_', 'options_');
        M_ = result.M_;
        dr = result.oo_.dr;
        assert(result.options_.order == ord && result.options_.pruning);
        assert(columns(innovations) == numel(M_.exo_names));
        reference = struct();
        reference.run_id = run_id;
        reference.model_source = source;
        reference.dr = dr;
        reference.variable_names = M_.endo_names;
        reference.shock_names = M_.exo_names;
        reference.state_names = M_.endo_names(dr.order_var(M_.nstatic+(1:M_.nspred)));
        reference.shock_cov = M_.Sigma_e;
        reference.innovations = innovations;
        reference.path = simult_(M_,result.options_,dr.ys,dr,innovations,ord);
        reference.order = ord;
        reference.dynare_version = dynare_version;
        reference.matlab_version = ['Octave ' version];
        save(fullfile(output_dir,[token '.mat']), '-struct', 'reference', '-v7');
        completed{end+1} = token;
    end
end
fid = fopen(fullfile(output_dir, 'export_complete.json'), 'w');
assert(fid >= 0);
fprintf(fid, '%s\n', jsonencode(struct('run_id', run_id, 'cases', {completed})));
fclose(fid);
fprintf('DYNARE_EXPORT_COMPLETE %s: %d cases\n', run_id, numel(completed));
end
