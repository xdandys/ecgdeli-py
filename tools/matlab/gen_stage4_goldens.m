function gen_stage4_goldens()
%GEN_STAGE4_GOLDENS  Tier-1 goldens for QRS_Detection and Check_R_Peaks_Multi.
%
%   Stage 4 ports the two QRS functions. Both are PURE in the sense that matters
%   here -- their inputs and outputs are their arguments and return values -- so,
%   exactly as gen_filter_goldens and gen_stage3_goldens argue, the committed
%   goldens need no instrumentation: call them, save both sides. The instrumented
%   CHECKPOINTS (Dx, rms_Dx_base, Bound_A/B, R_Cell, the per-beat @beat_pick) come
%   from `make goldens-deep`, are far too large to commit, and are what you bisect
%   with when one of these goes red.
%
%   THE RULE (PORTING-PLAN E11): a golden must satisfy y == f(x) for the x it
%   SHIPS. Every case below saves the exact filtered signal it called f with.
%
%   COVERAGE (PORTING-PLAN E17). "We have goldens for f" and "our goldens exercise
%   f's interesting branch" are different claims, and only the second is worth
%   anything. Stage 3 learned this the hard way: all 12 committed snippets have a
%   minimum RR of 256 ms, so Check_Small_RR's loop -- where B6 lives -- never ran
%   on any of them. Stage 4 has four times the branch count, so:
%     * gen_branches below crafts one fixture per branch, each cut from a REAL
%       record (Stage 2's lesson: resampled and synthetic signals smooth away the
%       quantisation that real bugs live in);
%     * tools/matlab/tally_stage4.py then counts, from MATLAB's OWN checkpoints
%       across the whole 218-record deep sweep, how often each branch actually
%       fired, and commits the counters. A counter that comes back zero is a
%       branch the port is free to get wrong.
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. Check_R_Peaks_Multi had
%   ZERO ground truth of any kind before this file -- no checkpoint, no golden, not
%   one byte. After that date it never can.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage4');
if ~exist(out, 'dir'); mkdir(out); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'pristine'));
rehash;

recs = gen_qrs_detection(root, out);
gen_check_r_peaks_multi(root, out);
gen_branches(root, out);

% The H==20 fallback needs the INSTRUMENTED tree -- it is an internal branch of the
% threshold sweep and produces no observable output of its own.
restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'instr'));
addpath(fullfile(root, 'build', 'matlab', 'rig'));
rehash;
gen_h20(root, out);

fprintf('\nstage4 goldens -> %s  (%d records x QRS_Detection, + Check_R_Peaks_Multi, + branches)\n', ...
        out, recs);
end


%% ------------------------------------------------------- the H==20 fallback
function gen_h20(root, out)
%   `:182-184`. If no threshold ever settles the region count, the sweep runs all
%   twenty steps and falls back to `threshold(mt)` -- the one that produced the
%   LARGEST DROP in detected regions.
%
%   The corpus tally says this branch fires on **0 of 219 records**, and that is not
%   an accident: on a healthy ECG the region count always plateaus, `dNR <= 0` fires,
%   and the sweep breaks long before H=20. So either the branch is dead or it needs a
%   degenerate signal -- and "we didn't reach it" is not an answer to that question.
%
%   This measures it. On a signal that yields at most ONE region at every threshold,
%   the `isempty(Bound_A) || size(Bound_A,1)==1` guard takes the `continue` at every
%   step, the loop never breaks, and H runs all the way to 20. Banking MATLAB's own H
%   values proves the branch is live and gives the port something to match.
tmp = fullfile(out, 'h20_ckpt');
H = struct();

L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
sig = double(L.signal(1:10000, :)); fs = 1000;
f = ECG_High_Low_Filter(sig, fs, 1, 40); f = Notch_Filter(f, fs, 50, 1);
[iso, ~, ~, ~] = Isoline_Correction(f);

t = (0:9999)' / fs;
cases = { 'healthy',  iso(:, 1), ...             % a real lead: must NOT reach H=20
          'slow_sine', sin(2 * pi * 0.5 * t), ...% degenerate: too few beats
          'ramp',      linspace(-1, 1, 10000)' };% degenerate: no region at all

for k = 1:2:numel(cases)
    nm = cases{k}; x = cases{k + 1};
    d = fullfile(tmp, nm);
    ECGDELI_CKPT_BEGIN(d);
    try
        QRS_Detection(x, fs);
    catch
        % B3 throws on the ramp. The checkpoints up to that point are still the point.
    end
    ECGDELI_CKPT_FLUSH();

    p = fullfile(d, 'QRS_Detection__thresh_sweep.mat');
    if ~exist(p, 'file')
        H.([nm '__maxH']) = 0;
        fprintf('    h20 %-11s no thresh_sweep checkpoint\n', nm);
        continue
    end
    S = load(p);
    hs = zeros(1, numel(S.H));
    for i = 1:numel(S.H); hs(i) = S.H{i}; end
    H.([nm '__maxH'])   = max(hs);
    H.([nm '__nsweep']) = numel(hs);
    fprintf('    h20 %-11s max(H) = %2d over %d sweep hits\n', nm, max(hs), numel(hs));
end

H.fs = fs;
H.slow_sine_signal = sin(2 * pi * 0.5 * t);
H.ramp_signal      = linspace(-1, 1, 10000)';
save(fullfile(out, 'h20.mat'), '-struct', 'H', '-v7');
rmdir(tmp, 's');
end


%% ------------------------------------------------------------ the demo chain
function [iso, fs] = load_isoline(root, rec)
%LOAD_ISOLINE  The demo's real chain: raw -> HP/LP(1,40) -> notch(50) -> isoline.
%   Identical to gen_goldens.m:85-87, so a Tier-1 golden and a Tier-2 checkpoint
%   describe the same signal and can be compared directly.
if strcmp(rec, 'example10s')
    L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
    sig = double(L.signal(1:10000, :));
    fs  = 1000;
else
    L = load(fullfile(root, 'data', 'mat', [rec '.mat']));
    sig = double(L.signal);
    fs  = double(L.fs);
end
filtered = ECG_High_Low_Filter(sig, fs, 1, 40);
filtered = Notch_Filter(filtered, fs, 50, 1);
[iso, ~, ~, ~] = Isoline_Correction(filtered);
end


%% -------------------------------------------------------------- QRS_Detection
function n = gen_qrs_detection(root, out)
%   One record per SAMPLE RATE -- the gate demands fs in {250,360,500,1000}, and
%   257 is in because INCART's odd rate is where mround/ceil window arithmetic
%   diverges (E8). All native; nothing resampled.
%
%   Two leads each: lead 1, and (on the 12-lead records) aVR -- lead 4 -- which is
%   the free source of a NEGATIVE dominant QRS, i.e. R_type = -1. corpus.toml
%   already says so: "aVR gives R_type=-1 and T_type<0 for free".
records = {'example10s', 'ptbxl__00001_hr', 'mitdb__106', 'incartdb__I01', 'qtdb__sel104'};

n = 0;
for k = 1:numel(records)
    rec = records{k};
    if ~strcmp(rec, 'example10s') && ~exist(fullfile(root, 'data', 'mat', [rec '.mat']), 'file')
        fprintf('  QRS_Detection  %-22s SKIP (not in data/mat)\n', rec);
        continue
    end
    [iso, fs] = load_isoline(root, rec);

    leads = 1;
    if size(iso, 2) >= 4; leads = [1, 4]; end   % lead 1 and aVR

    S = struct('fs', fs, 'record', rec, 'nleads', size(iso, 2), 'leads', leads);
    for j = 1:numel(leads)
        c = leads(j);
        x = iso(:, c);
        S.(sprintf('signal_%02d', c)) = x;               % the x that f was called with
        S.(sprintf('FPT_%02d', c))    = QRS_Detection(x, fs);
        % The 'peaksQRS' path (:449-465). Nothing in ECGdeli calls it, so this is
        % the ONLY golden it will ever have.
        S.(sprintf('FPT_peaks_%02d', c)) = QRS_Detection(x, fs, 'peaksQRS');
        % 'm' mutes; 'mute' -- the DOCUMENTED spelling -- cannot (B24). Both must
        % return the same table as the default call.
        S.(sprintf('FPT_mute_%02d', c)) = QRS_Detection(x, fs, 'm');
    end
    save(fullfile(out, ['qrs_detection__' rec '.mat']), '-struct', 'S', '-v7');
    fprintf('  QRS_Detection  %-22s fs=%-5g leads=[%s]  %d beats (lead 1)\n', ...
            rec, fs, num2str(leads), size(S.(sprintf('FPT_%02d', leads(1))), 1));
    n = n + 1;
end
end


%% -------------------------------------------------------- Check_R_Peaks_Multi
function gen_check_r_peaks_multi(root, out)
%   THE HIGHEST-VALUE GOLDEN IN THE STAGE. Before this file, Check_R_Peaks_Multi
%   had no ground truth anywhere in the project -- it would have been validated
%   entirely by proxy, through the twin it shares 150 lines with.
%
%   Five input FPTs, because the five things that distinguish it from
%   QRS_Detection are each invisible to at least one of them:
%     1. qrs_only  -- FPT_MultiChannel from Annotate_ECG_Multi(...,'QRS'). This is
%                     the REAL call site (Annotate_ECG_Multi.m:100) and nothing
%                     else reaches the function.
%     2. pqrst     -- a full P/QRS/T table. The ONLY fixture that can show columns
%                     1-3 and 9-13 surviving; on a QRS-only FPT that assertion is
%                     vacuously true (E17 again).
%     3. jittered  -- R peaks moved off the true peak. The function's entire
%                     PURPOSE is to move them back; on an already-exact FPT it is
%                     nearly an identity and proves nothing.
%     4. vicinity  -- the varargin{1} form. WB = ceil(0.09*fs/2), not ceil(0.05*fs).
%                     No caller passes it, so this is its only golden, ever.
%     5. short_rr  -- an FPT carrying a 100 ms RR. QRS_Detection would prune it at
%                     :475; this function has no prune, and "nothing was removed"
%                     is vacuously true without a fixture that HAS something to
%                     remove.
records = {'example10s', 'ptbxl__00001_hr', 'mitdb__106', 'incartdb__I01', 'qtdb__sel104'};

for k = 1:numel(records)
    rec = records{k};
    if ~strcmp(rec, 'example10s') && ~exist(fullfile(root, 'data', 'mat', [rec '.mat']), 'file')
        continue
    end
    [iso, fs] = load_isoline(root, rec);
    x = iso(:, 1);

    FPT_qrs   = Annotate_ECG_Multi(iso, fs, 'QRS');
    FPT_pqrst = Annotate_ECG_Multi(iso, fs, 'all');

    % Deterministic jitter -- the repo has exactly one randn (Create_Template.m:136)
    % and it is on a dead path; a golden generator must never add a second.
    jit = round(0.030 * fs);
    FPT_jit = FPT_qrs;
    step = (-1) .^ (1:size(FPT_jit, 1))';                % +-1, alternating
    FPT_jit(:, 6) = FPT_jit(:, 6) + jit * step;
    FPT_jit(:, 6) = min(max(FPT_jit(:, 6), 1), size(x, 1));

    % A 100 ms RR, planted by pulling beat 3 back towards beat 2.
    FPT_short = FPT_qrs;
    if size(FPT_short, 1) >= 3
        FPT_short(3, 6) = FPT_short(2, 6) + round(0.100 * fs);
    end

    S = struct('fs', fs, 'record', rec, 'signal', x, ...
               'in_qrs_only', FPT_qrs, 'in_pqrst', FPT_pqrst, ...
               'in_jittered', FPT_jit, 'in_short_rr', FPT_short, ...
               'vicinity', 0.09);
    S.out_qrs_only  = Check_R_Peaks_Multi(x, fs, FPT_qrs);
    S.out_pqrst     = Check_R_Peaks_Multi(x, fs, FPT_pqrst);
    S.out_jittered  = Check_R_Peaks_Multi(x, fs, FPT_jit);
    S.out_short_rr  = Check_R_Peaks_Multi(x, fs, FPT_short);
    S.out_vicinity  = Check_R_Peaks_Multi(x, fs, FPT_qrs, 0.09);

    save(fullfile(out, ['check_r_peaks_multi__' rec '.mat']), '-struct', 'S', '-v7');
    fprintf('  Check_R_Peaks_Multi  %-22s fs=%-5g  %d beats  (moved %d by jitter)\n', ...
            rec, fs, size(FPT_qrs, 1), sum(S.out_jittered(:, 6) ~= FPT_jit(:, 6)));
end
end


%% -------------------------------------------------------------- the branches
function gen_branches(root, out)
%   One fixture per branch that the ordinary records CANNOT reach. Each is cut or
%   spliced from a real record wherever that is possible.
B = struct();

[iso1k, fs1k] = load_isoline(root, 'example10s');
x1k = iso1k(:, 1);

% ---- B7: under 4 s -> n2 = -1 -> rms_Dx_base is never assigned -> throw at :186.
%      The crash golden B7_short_signal already pins the identifier; this one pins
%      that `fixed` mode has something sensible to return instead.
B.short_3s_signal = x1k(1:3000);
B.short_3s_fs     = fs1k;
B = probe(B, 'short_3s', @() QRS_Detection(x1k(1:3000), fs1k));

% ---- Just OVER the 4 s line: n2 = 0, which takes the `if ~n2` whole-signal
%      branch. This is the branch `fixed` mode routes a short signal INTO, so a
%      golden for it is what makes the B7 fix checkable rather than plausible.
B.short_5s_signal = x1k(1:5000);
B.short_5s_fs     = fs1k;
B.short_5s_FPT    = QRS_Detection(x1k(1:5000), fs1k);

% ---- Exactly a power of two. `:117` doubles l when length(signal) is already
%      2^k -- a branch that reads like a tautology and is not.
B.pow2_signal = x1k(1:8192);
B.pow2_fs     = fs1k;
B.pow2_FPT    = QRS_Detection(x1k(1:8192), fs1k);

% ---- A flat (dead) lead: warns, returns []. Does NOT throw.
B.flat_signal = zeros(5000, 1);
B.flat_fs     = fs1k;
B = probe(B, 'flat', @() QRS_Detection(zeros(5000, 1), fs1k));

% ---- B32: Ind_QRS_normal comes back EMPTY -> Template is all-NaN -> R_type = NaN
%      -> `if R_type>=0` is FALSE -> every biphasic beat silently takes the NEGATIVE
%      arm, whatever the lead's real polarity.
%
%      MEASURED, and it is NOT just a "fewer than 5 beats" bug -- which is what a
%      synthetic short cut would have taught us. `Ind_QRS_normal` is also empty
%      whenever the Poincare test rejects all but two beats, and on an IRREGULAR
%      rhythm that happens with a full complement of beats. The corpus tally counts
%      **203 leads** with a NaN R_type. So the fixture is a real one: EDB e0108
%      lead 2 (ST-T database, 250 Hz), where the rhythm is irregular enough that
%      nothing survives the 45-degree selection.
if exist(fullfile(root, 'data', 'mat', 'edb__e0108.mat'), 'file')
    [iso_b32, fs_b32] = load_isoline(root, 'edb__e0108');
    x_b32 = iso_b32(:, 2);
    B.nantemplate_signal = x_b32;
    B.nantemplate_fs     = fs_b32;
    B.nantemplate_FPT    = QRS_Detection(x_b32, fs_b32);
    fprintf('    nantemplate      edb__e0108 lead 2, fs=%g, %d beats\n', ...
            fs_b32, size(B.nantemplate_FPT, 1));
end

% ---- B33 / the unclamped +-WB template window (`:124`, and `QRS_Detection:315`).
%
%      MEASURED, and the first two fixtures I wrote did NOT reach it -- which is
%      the finding. Moving beat 2, or beat end-1, to the signal edge does nothing,
%      because `Ind_QRS_normal` is `find(index)+1` TRIMMED by `(2:end-1)`: the
%      survivor list is sorted ascending, so beat 2 (if it survives at all) is
%      always the FIRST entry and beat nR-1 always the LAST, and the trim always
%      drops both. The template can therefore only ever read beats 3..nR-2, and the
%      beat loop below it never indexes the signal at all -- it only compares I_ext
%      against the region bounds.
%
%      So B33 needs an INTERIOR beat within WB of an edge. Three ways, all real:
FPT_10s = Annotate_ECG_Multi(iso1k, fs1k, 'QRS');

%      (a) the realistic one: reuse an FPT after cropping the signal. Every beat in
%          the second half now sits past the end.
B.oob_crop_signal = x1k(1:5000);
B.oob_crop_fs     = fs1k;
B.oob_crop_FPT    = FPT_10s;
B = probe(B, 'crpm_oob_crop', @() Check_R_Peaks_Multi(x1k(1:5000), fs1k, FPT_10s));

%      (b) an FPT whose beats are packed into the first 20 samples -- a badly
%          labelled table. Interior beats then have R - WB < 1.
FPT_packed_head = zeros(20, 13); FPT_packed_head(:, 6) = (1:20)';
B.oob_signal          = x1k;
B.oob_fs              = fs1k;
B.oob_packed_head_FPT = FPT_packed_head;
B = probe(B, 'crpm_oob_head', @() Check_R_Peaks_Multi(x1k, fs1k, FPT_packed_head));

%      (c) the mirror, packed against the END.
FPT_packed_tail = zeros(20, 13);
FPT_packed_tail(:, 6) = (size(x1k, 1) - 19 : size(x1k, 1))';
B.oob_packed_tail_FPT = FPT_packed_tail;
B = probe(B, 'crpm_oob_tail', @() Check_R_Peaks_Multi(x1k, fs1k, FPT_packed_tail));

% ---- Fewer than 3 beats -> Check_R_Peaks_Multi's :89 guard -> []. Fires BEFORE
%      anything is built, unlike QRS_Detection's, which fires after QRS_region.
FPT_two = FPT_10s(1:2, :);
B.twobeat_FPT = FPT_two;
B = probe(B, 'crpm_two_beats', @() Check_R_Peaks_Multi(x1k, fs1k, FPT_two));

% ---- B3 UP THROUGH QRS_Detection. A lead on which no region ever survives the
%      5-250 ms length filter leaves R_Cell{j} empty for all three repetitions,
%      so nothing clears the 2-of-3 vote, M stays [], and Sync_R_Peaks.m:123 dies
%      on `sort(M(:,6))`. Stage 3 pinned B3 by calling Sync_R_Peaks directly;
%      nothing pinned it through its only real caller, which is where a user meets it.
%
%      MEASURED: a linear ramp does it. Sinusoids do NOT -- 1 Hz and 3 Hz both
%      yield 17-18 "beats", and 0.5 Hz returns an empty table via the <3 guard
%      instead. Deterministic by construction; the repo has exactly one randn and a
%      golden generator must never add a second.
ramp = linspace(-1, 1, 10000)';
B.noregion_signal = ramp;
B.noregion_fs     = fs1k;
B = probe(B, 'noregion', @() QRS_Detection(ramp, fs1k));

% ---- The OTHER empty-return path: enough signal to find regions, but fewer than 3
%      beats survive -> `:284` warns and returns []. audit_goldens.py lists
%      QRS_Detection@exit_too_few as "covered by crash goldens"; it was not. Now it is.
t = (0:9999)' / fs1k;
slow = sin(2 * pi * 0.5 * t);
B.toofew_signal = slow;
B.toofew_fs     = fs1k;
B = probe(B, 'toofew', @() QRS_Detection(slow, fs1k));

save(fullfile(out, 'branches.mat'), '-struct', 'B', '-v7');
fprintf('  branches               %d probes\n', ...
        numel(fieldnames(B)));
end


%% ------------------------------------------------------------------- helpers
function S = probe(S, name, fn)
%PROBE  Record whatever FN does -- throw or not. Mirrors gen_crash_goldens.
try
    r = fn();
    S.([name '__threw'])  = false;
    S.([name '__result']) = r;
    fprintf('    %-16s no throw  (%d x %d)\n', name, size(r, 1), size(r, 2));
catch ME
    S.([name '__threw'])      = true;
    S.([name '__identifier']) = ME.identifier;
    S.([name '__message'])    = ME.message;
    S.([name '__stack_line']) = ME.stack(1).line;
    S.([name '__stack_name']) = ME.stack(1).name;
    fprintf('    %-16s THROWS %s at %s:%d\n', name, ME.identifier, ...
            ME.stack(1).name, ME.stack(1).line);
end
end
