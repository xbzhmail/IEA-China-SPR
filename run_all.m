function run_all(pythonExe)
%RUN_ALL Reproduce the paper in Python and verify policy values in MATLAB.
%   Use run_all or run_all('/path/to/python') from this directory.
if nargin < 1, pythonExe = 'python'; end
root = fileparts(mfilename('fullpath'));
oldPath = path;
restore = onCleanup(@() path(oldPath));
addpath(fullfile(root,'Common'));

% Python sends scenario settings and results in a temporary MAT file.
auditFile = [tempname '.mat'];
cleanup = onCleanup(@() removeAudit(auditFile));
cmd = sprintf('"%s" "%s" --audit "%s"',pythonExe,fullfile(root,'run_all.py'),auditFile);
assert(system(cmd) == 0,'Python replication failed. See the preceding message.');
data = load(auditFile);
names = fieldnames(data);
assert(numel(names) == 44,'Incomplete set of evaluations.');

for j = 1:numel(names)
    spec = data.(names{j});
    P = spr_params(spec);
    M = spr_build_model(P);
    z = load(fullfile(root,'equilibria',[spec.policy '.mat']));
    sg.x = full(z.x);
    sg.rho = reshape(full(z.rho),M.ns,M.n1,M.n2);
    S = spr_evaluate_mixed(M,P,sg);
    costs = [S.V1(M.s0), S.V2(M.s0)]/1000;
    values = [costs S.normal S.mean_stock reshape(S.parts.',1,6)/1000];
    assert(max(abs(values - spec.reference)) < 1e-7,'Mismatch in %s',names{j});
end
fprintf('MATLAB and Python agree on %d evaluations.\n',numel(names));
end

function removeAudit(file)
if isfile(file), delete(file); end
end
