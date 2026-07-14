function gen_goldens(tree, manifest, outdir, varargin)
%GEN_GOLDENS  Sweep the corpus and dump goldens.
%
%   gen_goldens(TREE, MANIFEST, OUTDIR)
%   gen_goldens(TREE, MANIFEST, OUTDIR, SHARD, NSHARDS)
%
%   TREE      'instr'    -> Tier-2 "deep": every checkpoint, every lead
%             'pristine' -> Tier-3 "broad": FPTs and features only
%   MANIFEST  data/manifest.json, written by tools/fetch_corpus.py. Each record
%             names a .mat holding `signal` (N x leads) and `fs`. Python owns the
%             WFDB decoding; MATLAB never has to.
%
%   RESUMABLE. One output directory per record, skipped if already present. A
%   30-hour monolithic job that dies at hour 28 against a hard license deadline
%   is a project-ending event; this makes a re-run cost only what it lost.
%
%   CRASHES ARE GOLDENS. Several ECGdeli defects (B7 below 4 s, B15 below 224 Hz,
%   B8, B1) manifest as thrown errors. Those are part of the specification the
%   port must reproduce, so the identifier, message and stack are saved exactly
%   like any other golden -- the port is validated against MATLAB's failures, not
%   just its successes.

if nargin < 5
    shard = 1; nshards = 1;
else
    shard = varargin{1}; nshards = varargin{2};
end

root    = fileparts(fileparts(fileparts(mfilename('fullpath'))));
treedir = fullfile(root, 'build', 'matlab', tree);
rigdir  = fullfile(root, 'build', 'matlab', 'rig');

restoredefaultpath;
addpath(treedir);
addpath(rigdir);
rehash;

deep = strcmp(tree, 'instr');
recs = jsondecode(fileread(fullfile(root, manifest)));
if ~iscell(recs); recs = num2cell(recs); end

fprintf('gen_goldens: tree=%s  records=%d  shard=%d/%d  deep=%d\n', ...
        tree, numel(recs), shard, nshards, deep);

for n = shard:nshards:numel(recs)
    rec  = recs{n};
    rdir = fullfile(root, outdir, rec.id);

    if exist(fullfile(rdir, 'DONE'), 'file')
        fprintf('[%4d/%4d] %-24s skip (done)\n', n, numel(recs), rec.id);
        continue
    end
    if ~exist(rdir, 'dir'); mkdir(rdir); end

    t0 = tic;
    try
        process_record(rec, rdir, deep, root);
        status = 'ok';
    catch ME
        % The failure IS the golden.
        err = struct('identifier', ME.identifier, ...
                     'message',    ME.message, ...
                     'stack_name', {{ME.stack.name}}, ...
                     'stack_line', {{ME.stack.line}});
        save(fullfile(rdir, 'ERROR.mat'), '-struct', 'err', '-v7');
        status = ['ERROR: ' ME.identifier];
    end

    fid = fopen(fullfile(rdir, 'DONE'), 'w'); fprintf(fid, '%s\n', status); fclose(fid);
    fprintf('[%4d/%4d] %-24s %-40s %6.1fs\n', n, numel(recs), rec.id, status, toc(t0));
end

fprintf('gen_goldens: shard %d/%d complete\n', shard, nshards);
end


function process_record(rec, rdir, deep, root)
L      = load(fullfile(root, rec.mat));
signal = double(L.signal);
fs     = double(L.fs);
nleads = size(signal, 2);

% The demo's real chain: raw -> HP/LP -> notch -> isoline. (ECG_Baseline_Removal
% is computed and then discarded by Annotate_ExampleECG.m; see PARITY.)
filtered = ECG_High_Low_Filter(signal, fs, 1, 40);
filtered = Notch_Filter(filtered, fs, 50, 1);
[isoline, offset, ~, ~] = Isoline_Correction(filtered);
save(fullfile(rdir, 'filtered.mat'), 'isoline', 'offset', 'fs', '-v7');

if ~deep
    % Tier 3: the parity sweep. Straight through the real entry point.
    [FPT_MultiChannel, FPT_Cell] = Annotate_ECG_Multi(isoline, fs);
    amp  = ExtractAmplitudeFeaturesFromFPT(FPT_Cell, isoline);
    [tim_leadwise, tim_sync] = ExtractIntervalFeaturesFromFPT(FPT_Cell, FPT_MultiChannel);
    save(fullfile(rdir, 'fpt.mat'), 'FPT_MultiChannel', 'FPT_Cell', ...
         'amp', 'tim_leadwise', 'tim_sync', '-v7');
    return
end

% Tier 2: replicate Annotate_ECG_Multi.m:97-138 so each detector call has a
% natural BEGIN/FLUSH bracket and every checkpoint hit is unambiguously
% attributable to one (record, lead, function).
FPT_Cell = cell(nleads, 1);
for k = 1:nleads
    ECGDELI_CKPT_BEGIN(fullfile(rdir, sprintf('lead%02d', k), 'QRS_Detection'));
    FPT_Cell{k} = QRS_Detection(isoline(:, k), fs);
    ECGDELI_CKPT_FLUSH();
end

[FPT_MC_qrs, FPT_Cell] = Sync_Beats(FPT_Cell, fs);     % Annotate_ECG_Multi:117

% Annotate_ECG_Multi.m:100 -- the fpt_flag path. This is the ONLY call site of
% Check_R_Peaks_Multi in the whole toolbox, and the default 'all' chain never
% reaches it, so the self-check below is untouched by this block. It is driven
% here because the deep sweep is the only thing that will ever see that function
% at all five sample rates with a live licence, and before Stage 4 it had not one
% byte of ground truth anywhere.
%
% It CAN throw: it puts no bounds check on the +-WB template window (B33), and it
% takes a caller-supplied FPT, so a beat within WB of either edge indexes off the
% end. That throw is a golden like any other -- but it must not cost us the T/P
% checkpoints for the rest of the record, hence the per-lead try/catch.
CRPM_Cell = cell(nleads, 1);
CRPM_Err  = cell(nleads, 1);
for k = 1:nleads
    ECGDELI_CKPT_BEGIN(fullfile(rdir, sprintf('lead%02d', k), 'Check_R_Peaks_Multi'));
    try
        CRPM_Cell{k} = Check_R_Peaks_Multi(isoline(:, k), fs, FPT_MC_qrs);
        CRPM_Err{k}  = '';
    catch ME
        CRPM_Cell{k} = [];
        CRPM_Err{k}  = ME.identifier;
    end
    ECGDELI_CKPT_FLUSH();
end
save(fullfile(rdir, 'crpm.mat'), 'FPT_MC_qrs', 'CRPM_Cell', 'CRPM_Err', '-v7');

for k = 1:nleads
    ECGDELI_CKPT_BEGIN(fullfile(rdir, sprintf('lead%02d', k), 'T_Detection'));
    FPT_Cell{k} = T_Detection(isoline(:, k), fs, FPT_Cell{k});
    ECGDELI_CKPT_FLUSH();

    ECGDELI_CKPT_BEGIN(fullfile(rdir, sprintf('lead%02d', k), 'P_Detection'));
    FPT_Cell{k} = P_Detection(isoline(:, k), fs, FPT_Cell{k});
    ECGDELI_CKPT_FLUSH();
end

[FPT_MultiChannel, FPT_Cell] = Sync_Beats(FPT_Cell, fs);   % Annotate_ECG_Multi:138
save(fullfile(rdir, 'fpt.mat'), 'FPT_MultiChannel', 'FPT_Cell', '-v7');

% SELF-CHECK. The loop above is a hand transcription of Annotate_ECG_Multi's
% body. If it ever drifts from the real thing, every deep golden silently
% describes a pipeline that does not exist. So run the real one and demand
% equality. (Checkpoints stay disarmed here, and G-instr-2 already proved that
% makes no difference.)
[ref_MC, ref_Cell] = Annotate_ECG_Multi(isoline, fs);
if ~isequaln(ref_MC, FPT_MultiChannel)
    error('ECGdeli:driverDrift', ...
          'deep driver disagrees with Annotate_ECG_Multi on FPT_MultiChannel');
end
for k = 1:nleads
    if ~isequaln(ref_Cell{k}, FPT_Cell{k})
        error('ECGdeli:driverDrift', ...
              'deep driver disagrees with Annotate_ECG_Multi on FPT_Cell{%d}', k);
    end
end
end
