function gen_stage10_goldens()
%GEN_STAGE10_GOLDENS  Ground truth for the two feature functions + full-pipeline parity.
%
%   ExtractAmplitudeFeaturesFromFPT and ExtractIntervalFeaturesFromFPT are OFF the hot path
%   -- nothing in ECGdeli calls either; Annotate_ExampleECG.m calls them at the very end.
%   Like Stage 9, we bank the FULL INPUTS AND OUTPUTS of each, driven across the corpus.
%
%   Unlike Stage 9 (which ran one lead at a time), the feature functions are inherently
%   MULTI-lead -- they `cat(3, FPT_Cell{:})` and take cross-lead maxk/mink -- so each fixture
%   is a WHOLE record run through the exact Annotate_ExampleECG.m pipeline:
%
%       raw -> ECG_High_Low_Filter(.,1,40) -> Notch_Filter(.,50,1) -> Isoline_Correction
%           -> Annotate_ECG_Multi(.,fs)  ('all')   % -> FPT_MultiChannel, FPT_Cell
%           -> ExtractAmplitudeFeaturesFromFPT(FPT_Cell, x)
%           -> ExtractIntervalFeaturesFromFPT(FPT_Cell, FPT_MultiChannel)
%
%   The banked `signal` is MATLAB's OWN filtered+isoline signal (E11), so the feature gate and
%   the corpus full-pipeline gate both read exactly what the feature functions and Annotate read
%   -- immune to any Python filter drift, and identical to how Stage 8's e2e gate is fed. The
%   UNfiltered record is deliberately NOT banked: the one "exact pipeline from raw" check runs on
%   the bundled example, whose raw signal is in the submodule, and filter-from-raw parity across
%   the corpus is already Stage 2's gate. Plus FPT_Cell (cat to N x 13 x L), FPT_MultiChannel,
%   and the three output arrays.
%
%   B34/B35 go live here: FPT_Cell carries `Sync_Beats`' fabricated median rows for beats a
%   lead missed, and the feature arrays read them as measurements. That is the point -- the
%   golden bakes them in so the Python port is pinned to reproduce them, not to "correct" them.
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. After that nothing here can be
%   re-run, and these are the only feature goldens the project will ever have.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage10');        % Tier 1 -- committed
outf = fullfile(root, 'build', 'mat', 'stage10_full');   % Tier 2 -- gitignored
if ~exist(out,  'dir'); mkdir(out);  end
if ~exist(outf, 'dir'); mkdir(outf); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'instr'));
addpath(fullfile(root, 'build', 'matlab', 'rig'));
rehash;

fprintf('gen_stage10_goldens: ExtractAmplitude/IntervalFeaturesFromFPT + full pipeline\n');

% Tier-1 committed: small, rate-diverse, cut short to satisfy `make check-size`.
tier1 = {'example10s', 'mitdb__100', 'qtdb__sel100', 'ludb__data_1'};
% Tier-2: everything fetched. All leads (feature functions are multi-lead).
tier2 = manifest_ids(root);

gen_b25_semantics(out);                 % the QTc/Framingham + 2.* constant, unbuyable later
gen_sweep(root, out,  tier1, true);     % Tier 1 -- committed
gen_sweep(root, outf, tier2, false);    % Tier 2 -- the corpus sweep (slow)

fprintf('gen_stage10_goldens: done -> %s (Tier 1), %s (Tier 2)\n', out, outf);
end


% =========================================================================
% The sweep -- whole records through the example pipeline, then both feature fns.
% =========================================================================
function gen_sweep(root, out, recs, tier1)
ncap = 0;
for r = 1:numel(recs)
    try
        [raw, fs] = load_record(root, recs{r});
    catch
        fprintf('  sweep %-34s skip (not fetched)\n', recs{r});
        continue
    end
    % Cut FIRST (E11), then run the exact Annotate_ExampleECG.m pipeline.
    nsec = ternary(tier1, 5, 15);
    raw = raw(1:min(round(nsec * fs), size(raw, 1)), :);

    try
        x = ECG_High_Low_Filter(raw, fs, 1, 40);
        x = Notch_Filter(x, fs, 50, 1);
        x = Isoline_Correction(x);
        [FPT_MultiChannel, FPT_Cell] = Annotate_ECG_Multi(x, fs);
    catch ME
        fprintf('  sweep %-30s  pipeline THREW %s\n', recs{r}, ME.identifier);
        continue
    end

    if size(FPT_MultiChannel, 1) < 3 || isempty(FPT_Cell)
        fprintf('  sweep %-30s  <3 consensus beats, skip\n', recs{r});
        continue
    end

    amp                 = ExtractAmplitudeFeaturesFromFPT(FPT_Cell, x);
    [intv_lw, intv_sync] = ExtractIntervalFeaturesFromFPT(FPT_Cell, FPT_MultiChannel);

    S = struct();
    S.fs               = fs;
    S.record           = recs{r};
    S.signal           = x;                      % MATLAB's own filtered signal (E11)
    S.FPT_Cell         = cat(3, FPT_Cell{:});    % N x 13 x L
    S.FPT_MultiChannel = FPT_MultiChannel;       % B x 13
    S.amp              = amp;                     % 12 x N x 5
    S.intv_lw          = intv_lw;                 % L x N x 7
    S.intv_sync        = intv_sync;               % N x 8

    fn = fullfile(out, sprintf('sweep__%s.mat', recs{r}));
    save(fn, '-struct', 'S', '-v7');
    ncap = ncap + 1;
    fprintf('  sweep %-30s @%4d Hz  %d leads  %d beats\n', ...
            recs{r}, fs, numel(FPT_Cell), size(FPT_MultiChannel, 1));
end
fprintf('  sweep banked %d records to %s\n', ncap, out);
end


% =========================================================================
% B25 semantics -- the hard-coded 2.* and the Framingham QTc constants. These are what the
% `fixed` arm must reproduce/repair; pin them so the Python constants are checkable after
% the deadline without re-running the pipeline.
% =========================================================================
function gen_b25_semantics(out)
S = struct();
S.strict_factor = 2.0;                                  % `.m:53-85` hard-coded 2.*
% QTc(framingham): 1000*(QT/1000 + 0.154*(1 - 0.001*RR)), QT & RR in ms.
QT = 400; RR = 900;                                     % ms
S.qtc_framingham = 1000.*(QT./1000 + 0.154.*(1 - 0.001.*RR));
S.qt_in = QT; S.rr_in = RR;
% maxk/mink NaN-last on a row with a failed lead: [10 NaN 30] -> maxk 2 = [30 10].
v = [10 NaN 30];
S.maxk2 = maxk(v, 2, 2);
S.mink2 = mink(v, 2, 2);
save(fullfile(out, 'b25_semantics.mat'), '-struct', 'S', '-v7');
fprintf('  b25 semantics   factor=%g qtc=%g\n', S.strict_factor, S.qtc_framingham);
end


% =========================================================================
% helpers (copied from gen_stage9_goldens -- kept local, no shared rig dependency)
% =========================================================================
function ids = manifest_ids(root)
recs = jsondecode(fileread(fullfile(root, 'data', 'manifest.json')));
if ~iscell(recs); recs = num2cell(recs); end
ids = cell(1, numel(recs));
for k = 1:numel(recs); ids{k} = recs{k}.id; end
end


function [sig, fs] = load_record(root, rec)
if strcmp(rec, 'example10s')
    L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
    sig = double(L.signal(1:10000, :)); fs = 1000;
    return
end
recs = jsondecode(fileread(fullfile(root, 'data', 'manifest.json')));
if ~iscell(recs); recs = num2cell(recs); end
for k = 1:numel(recs)
    if strcmp(recs{k}.id, rec)
        L   = load(fullfile(root, recs{k}.mat));
        sig = double(L.signal);
        fs  = double(L.fs);
        return
    end
end
error('gen_stage10:no_record', 'record %s is not in data/manifest.json', rec);
end


function v = ternary(c, a, b)
if c; v = a; else; v = b; end
end
