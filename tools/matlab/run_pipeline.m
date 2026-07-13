function run_pipeline(tree, ckptdir, nsamples, outfile)
%RUN_PIPELINE  Run the ECGdeli demo pipeline against one build tree and save the FPTs.
%
%   run_pipeline(TREE, CKPTDIR, NSAMPLES, OUTFILE)
%
%   TREE      'pristine' | 'instr'
%   CKPTDIR   '' to leave checkpoints disarmed; a path to arm them
%   NSAMPLES  0 for the whole record, otherwise a leading slice
%   OUTFILE   .mat receiving FPT_MultiChannel and FPT_Cell
%
%   This is the workhorse behind G-instr-2 (inertness). Running it three ways --
%   pristine, instr-with-checkpoints-off, instr-with-checkpoints-on -- and
%   demanding bit-identical FPTs is what licenses every golden the rig emits.
%   G-instr-1 only proves the inserted lines are *removable*; this proves they
%   are *inert*.
%
%   It also enforces G-instr-3: every ECGdeli function must resolve inside the
%   active tree, checked once after addpath and AGAIN after the first
%   Annotate_ECG_Multi call -- because that function runs its own addpath.

root    = fileparts(fileparts(fileparts(mfilename('fullpath'))));
treedir = fullfile(root, 'build', 'matlab', tree);
rigdir  = fullfile(root, 'build', 'matlab', 'rig');

if ~exist(treedir, 'dir')
    error('ECGdeli:noTree', 'missing build tree %s -- run `make instrument`', treedir);
end

% Deliberately NOT addpath(porting/original): exactly one tree may be reachable,
% so shadowing is structurally impossible rather than merely unlikely.
restoredefaultpath;
addpath(treedir);
addpath(rigdir);
rehash;

assert_tree(treedir, 'after addpath');

L   = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
ecg = L.signal;
Fs  = 1000;
if nsamples > 0
    ecg = ecg(1:nsamples, :);
end

% The demo's actual chain. Note ECG_Baseline_Removal is NOT in it: the example
% script computes it and then feeds the RAW ecg to the filter (see PARITY B28-adj).
filtered = ECG_High_Low_Filter(ecg, Fs, 1, 40);
filtered = Notch_Filter(filtered, Fs, 50, 1);
[isoline, offset, ~, ~] = Isoline_Correction(filtered);

armed = ~isempty(ckptdir);
if armed
    ECGDELI_CKPT_BEGIN(ckptdir);
end

[FPT_MultiChannel, FPT_Cell] = Annotate_ECG_Multi(isoline, Fs);

if armed
    tags = ECGDELI_CKPT_FLUSH();
    fprintf('  checkpoints fired: %d distinct tags\n', numel(tags));
end

% Annotate_ECG_Multi:51 runs addpath(genpath('../Filtering')). Re-assert.
assert_tree(treedir, 'after Annotate_ECG_Multi');

outdir = fileparts(outfile);
if ~isempty(outdir) && ~exist(outdir, 'dir')
    mkdir(outdir);
end
save(outfile, 'FPT_MultiChannel', 'FPT_Cell', 'offset', '-v7');
fprintf('  %s -> %s (%d beats)\n', tree, outfile, size(FPT_MultiChannel, 1));
end


function assert_tree(treedir, when)
%ASSERT_TREE  G-instr-3: no ECGdeli function may resolve outside the active tree.
names = dir(fullfile(treedir, '*.m'));
for k = 1:numel(names)
    fname = erase(names(k).name, '.m');
    resolved = which(fname);
    if ~strncmp(resolved, treedir, numel(treedir))
        error('ECGdeli:shadowed', ...
              'G-instr-3 FAILED %s: %s resolves to %s, outside %s', ...
              when, fname, resolved, treedir);
    end
end
end
