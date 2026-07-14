function gen_stage3_goldens()
%GEN_STAGE3_GOLDENS  Goldens for the FPT model and the four pure helpers.
%
%   Stage 3 ports Check_Position_ECG_Waves, Check_Small_RR, l_operator and
%   Sync_R_Peaks, and builds the 1-based <-> 0-based FPT adapter. All four
%   helpers are PURE: their inputs and outputs are their arguments and return
%   values, so -- exactly as gen_filter_goldens argues for Stage 2 -- no
%   instrumentation is needed. Call them, save both sides.
%
%   THE RULE (PORTING-PLAN E11, learned the hard way in Stage 2): a golden must
%   satisfy y == f(x) for the x it SHIPS. Every case below saves its input.
%   Note that this makes the *provenance* of an input irrelevant to the golden's
%   validity -- a synthetic table and a table reconstructed from a real record
%   are equally sound, because the ground truth is MATLAB's f applied to the
%   very bytes we ship. Only coverage depends on where x came from.
%
%   COVERAGE (PORTING-PLAN E17). The 12 committed snippet FPTs have a minimum RR
%   of 256 ms, so Check_Small_RR's `while ~isempty(RR250pos)` loop never runs on
%   any of them -- B6 lives inside that loop, and a golden built only from those
%   records would pass against a port that omitted the loop entirely. Measured
%   across the whole corpus, 7 of 218 records DO reach it (mitdb 106/107/200/203,
%   qtdb sel49/sel102/sel104 -- vindicating corpus.toml's own note that mitdb/106
%   exists "because of Check_Small_RR"). Those are banked here, alongside a
%   synthetic battery that pins every remaining arm. The generator ASSERTS that
%   the loop fired; a Stage-3 golden set in which it never ran is a failure, not
%   a pass.
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. Two goldens here exist
%   only because that date has not passed yet and cannot be produced afterwards:
%   an FPT that genuinely contains the NaN "detection failed" sentinel, and an
%   Annotate_ECG_Multi(...,'QRS') table. Neither exists anywhere on disk today.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage3');
if ~exist(out, 'dir'); mkdir(out); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'pristine'));
rehash;

gen_l_operator(out);
gen_check_position(out);
n_fired = gen_check_small_rr(root, out);
gen_sync_r_peaks(root, out);
gen_fpt_sentinels(root, out);

if n_fired == 0
    error('ECGdeli:stage3:uncovered', ...
          ['NO Check_Small_RR golden entered the while loop. B6 is inside it. ' ...
           'A golden set that cannot see the bug it exists to pin is worthless ' ...
           '-- see PORTING-PLAN E17.']);
end
fprintf('\nstage3 goldens -> %s  (Check_Small_RR loop fired in %d golden(s))\n', out, n_fired);
end


%% ------------------------------------------------------------------ l_operator
function gen_l_operator(out)
%   l_operator(x,y,varargin) -> (2*x'*y)/(x'*x + y'*y), or 1 when both are zero.
%   Its only caller (Create_Template.m:180) always passes two column vectors and
%   never passes the option, so the 'centered' branch is untested-by-caller --
%   which is exactly why it needs a golden of its own.
name = {}; x = {}; y = {}; opt = {}; lop = [];

    function add(nm, xi, yi, oi)
        name{end+1} = nm; x{end+1} = xi; y{end+1} = yi; opt{end+1} = oi; %#ok<AGROW>
        if isempty(oi)
            lop(end+1) = l_operator(xi, yi); %#ok<AGROW>
        else
            lop(end+1) = l_operator(xi, yi, oi); %#ok<AGROW>
        end
    end

a = [1; 2; 3; 4; 5];
add('identical',        a,            a,            '');
add('negated',          a,            -a,           '');
add('orthogonal',       [1; 0; -1],   [0; 1; 0],    '');
add('both_zero',        zeros(4, 1),  zeros(4, 1),  '');   % the degenerate -> 1
add('one_zero',         a,            zeros(5, 1),  '');
add('scaled',           a,            2 * a,        '');
add('offset_noncent',   a + 10,       a,            'non_centered');
add('offset_centered',  a + 10,       a,            'centered');   % the untested branch
add('centered_zero',    ones(5, 1),   ones(5, 1),   'centered');   % centering -> both zero -> 1
add('row_vector_x',     a',           a,            '');           % silently transposed
add('row_both',         a',           a',           '');
add('single_sample',    5,            3,            '');
add('real_beats',       sin((1:200)' / 10), sin((1:200)' / 10 + 0.3), '');

S = struct('name', {name}, 'x', {x}, 'y', {y}, 'opt', {opt}, 'lop', lop);
save(fullfile(out, 'l_operator.mat'), '-struct', 'S', '-v7');
fprintf('  l_operator                  %d cases\n', numel(name));

% The three error paths, pinned as throws.
E = struct();
E = probe(E, 'err_length',  @() l_operator([1; 2; 3], [1; 2]));
E = probe(E, 'err_option',  @() l_operator([1; 2], [1; 2], 'nonsense'));
E = probe(E, 'err_matrix',  @() l_operator(ones(3, 2), ones(3, 2)));
E = probe(E, 'err_empty',   @() l_operator([], []));
save(fullfile(out, 'l_operator_errors.mat'), '-struct', 'E', '-v7');
end


%% ----------------------------------------------- Check_Position_ECG_Waves
function gen_check_position(out)
%   Reads columns 2 (P peak), 6 (R), 11 (T peak) -- but ONLY those whose column
%   sum is > 0 (:51). Two consequences the synthetic cases below pin:
%     * a QRS-only FPT selects one wave, sum(ind_waves)==1, and the whole body is
%       skipped: pure pass-through, nothing removed.
%     * sum() PROPAGATES NaN, and NaN > 0 is false -- so a single NaN cell makes
%       the entire wave read as ABSENT and silently degrades the ordering check.
name = {}; in_FPT = {}; out_FPT = {}; removed = {};

    function add(nm, F)
        [C, r] = Check_Position_ECG_Waves(F);
        name{end+1} = nm; in_FPT{end+1} = F; %#ok<AGROW>
        out_FPT{end+1} = C; removed{end+1} = r; %#ok<AGROW>
    end

    function F = beats(P, R, T)
        %BEATS  An N x 13 table with P peak (col 2), R (col 6), T peak (col 11).
        F = zeros(numel(R), 13);
        F(:, 2) = P(:); F(:, 6) = R(:); F(:, 11) = T(:);
    end

% In order: P < R < T within a beat, and T(i) < P(i+1) between beats.
good = beats([100 900 1700], [200 1000 1800], [400 1200 2000]);
add('in_order', good);

% remove1: beat 2 has P AFTER R -- the intra-beat diff goes non-positive.
bad1 = good; bad1(2, 2) = 1100;
add('intra_beat_out_of_order', bad1);

% remove2: beat 1's T lands after beat 2's P -- the inter-beat test at :62.
bad2 = good; bad2(1, 11) = 950;
add('inter_beat_overlap', bad2);

% Both at once, on different beats.
bad3 = good; bad3(2, 2) = 1100; bad3(1, 11) = 950;
add('both_criteria', bad3);

% Every beat bad -> everything removed, empty table out.
add('all_removed', beats([300 1100 1900], [200 1000 1800], [400 1200 2000]));

% QRS only: one wave present -> sum(ind_waves) == 1 -> body skipped entirely.
qrs = zeros(3, 13); qrs(:, 6) = [200; 1000; 1800];
add('qrs_only_passthrough', qrs);

% P and R only (no T): the inter-beat test becomes R(i) < P(i+1).
pr = zeros(3, 13); pr(:, 2) = [100; 900; 1700]; pr(:, 6) = [200; 1000; 1800];
add('p_and_r_only', pr);

% NaN in the T column: sum -> NaN, NaN > 0 is false -> T reads as ABSENT.
nan_t = good; nan_t(2, 11) = NaN;
add('nan_makes_wave_absent', nan_t);

add('single_beat', beats(100, 200, 400));
add('two_beats', beats([100 900], [200 1000], [400 1200]));
add('empty', zeros(0, 13));

S = struct('name', {name}, 'in_FPT', {in_FPT}, 'out_FPT', {out_FPT}, ...
           'removed_index', {removed});
save(fullfile(out, 'check_position_ecg_waves.mat'), '-struct', 'S', '-v7');
fprintf('  Check_Position_ECG_Waves    %d cases\n', numel(name));
end


%% ------------------------------------------------------------ Check_Small_RR
function n_fired = gen_check_small_rr(root, out)
%   Reads column 6 only. Removes one R of every RR interval <= 250 ms, choosing
%   WHICH one by a roughness comparison (:53-63) that carries B6.
%
%   With k = RR250pos(i) and Rloc = R(k-2 .. k+3):
%     RR1 (:55) is the RR series with beat k   removed -> d1 = its roughness
%     RR2 (:56) is the RR series with beat k+1 removed -> d2 = its roughness
%   Lower roughness = the better hypothesis. So d1 > d2 means "dropping k leaves
%   the ROUGHER series", and we should therefore drop k+1. Line 59 does the
%   opposite. The two `roughness_*` cases below are built so that the correct
%   answer is unambiguous and MATLAB visibly gets it wrong.
n_fired = 0;
name = {}; in_FPT = {}; out_FPT = {}; removed = {}; fs_v = [];

    function add(nm, R, fs)
        F = zeros(numel(R), 13); F(:, 6) = R(:);
        [C, r] = Check_Small_RR(F, fs);
        name{end+1} = nm; in_FPT{end+1} = F; fs_v(end+1) = fs; %#ok<AGROW>
        out_FPT{end+1} = C; removed{end+1} = r; %#ok<AGROW>
        if ~isempty(r); n_fired = n_fired + 1; end
    end

% fs = 1000, so one sample == one millisecond and the thresholds read directly.

% B6, case A: a SPURIOUS beat at 2700 sits 100 ms after the TRUE beat at 2600.
%   Dropping the spurious 2700 leaves a perfectly regular 800 ms series (d2 = 0).
%   Dropping the true 2600 leaves a ragged one (d1 = 400).
%   d1 > d2 is TRUE, so :60 removes k -- the TRUE beat -- and keeps the artefact.
add('roughness_drops_true_beat_A', [1000 1800 2600 2700 3400 4200 5000 5800], 1000);

% B6, case B: the mirror image -- the spurious beat at 3300 sits 100 ms BEFORE
%   the true beat at 3400. Now d1 = 0 and d2 = 400, so :62 removes k+1 -- again
%   the true beat. Both arms of the `if` are exercised; both give the wrong beat.
add('roughness_drops_true_beat_B', [1000 1800 2600 3300 3400 4200 5000 5800], 1000);

% The two edge branches, which bypass the roughness test entirely.
add('edge_low_k_lt_3',  [1000 1100 1900 2700 3500 4300], 1000);          % :64 -> remove k+1
add('edge_high_k_gt_n3', [1000 1800 2600 3400 4200 4300], 1000);         % :66 -> remove k

% The threshold is `<= 250`, inclusive. These two differ by one sample and must
% land on opposite sides of it.
add('boundary_exactly_250', [1000 1800 2600 2850 3650 4450 5250 6050], 1000);
add('boundary_251',         [1000 1800 2600 2851 3651 4451 5251 6051], 1000);

% Three consecutive short RRs: the `for` loop nominates row 3 twice, so `remove`
% carries DUPLICATE indices. MATLAB tolerates that in `FPT_Checked(remove,:)=[]`
% and so does np.delete -- but only if the port does not "tidy" it into a set.
add('duplicate_remove_indices', [1000 1100 1200 1300 2100], 1000);

% The R = 0 "not detected" sentinel sitting in the middle of a real table.
add('r_zero_sentinel', [1000 0 1800 2600 3400], 1000);

add('no_short_rr',  [1000 1800 2600 3400], 1000);
add('single_beat',  1000, 1000);
add('two_beats',    [1000 1800], 1000);
add('two_beats_short', [1000 1100], 1000);
add('empty', zeros(0, 1), 1000);

% Non-1000 Hz, where the samples->ms conversion actually does something. 250 ms
% at 360 Hz is 90 samples; at 257 Hz it is 64.25 -- a non-integer, which is where
% mround-style off-by-ones would surface.
add('fs_360', [360 648 720 1008 1296 1584 1872 2160], 360);
add('fs_257', [257 463 514 720 926 1132 1338 1544], 257);

S = struct('name', {name}, 'in_FPT', {in_FPT}, 'fs', fs_v, ...
           'out_FPT', {out_FPT}, 'removed_index', {removed});
save(fullfile(out, 'check_small_rr_synth.mat'), '-struct', 'S', '-v7');
fprintf('  Check_Small_RR (synthetic)  %d cases, %d entered the loop\n', ...
        numel(name), n_fired);

% --- and the same function on REAL detections -----------------------------
%   The table Check_Small_RR actually receives on the live path is Sync_R_Peaks'
%   voted+sorted+uniqued M (:122-133) -- NOT the raw per-lead R peaks, which sit
%   milliseconds apart and are merged by the 100 ms vote long before they get
%   here. `voted_table` below rebuilds that M so we have a REALISTIC x. It is a
%   helper for CONSTRUCTING AN INPUT, never a reference output: the ground truth
%   stays MATLAB's Check_Small_RR applied to the exact bytes we ship.
records = {'mitdb__106', 'mitdb__107', 'mitdb__200', 'mitdb__203', ...
           'qtdb__sel49', 'qtdb__sel102', 'qtdb__sel104'};
rname = {}; rin = {}; rout = {}; rrem = {}; rfs = [];
for k = 1:numel(records)
    L = load(fullfile(root, 'data', 'mat', [records{k} '.mat']));
    sig = double(L.signal); fs = double(L.fs);
    f = ECG_High_Low_Filter(sig, fs, 1, 40);
    f = Notch_Filter(f, fs, 50, 1);
    f = Isoline_Correction(f);

    FPT_Cell = cell(size(f, 2), 1);
    for c = 1:size(f, 2); FPT_Cell{c} = QRS_Detection(f(:, c), fs); end

    M = voted_table(FPT_Cell, fs);
    [C, r] = Check_Small_RR(M, fs);
    rname{end+1} = records{k}; rin{end+1} = M;  %#ok<AGROW>
    rout{end+1} = C; rrem{end+1} = r; rfs(end+1) = fs; %#ok<AGROW>
    if ~isempty(r); n_fired = n_fired + 1; end
    fprintf('    %-14s %3d beats -> %3d  (%d removed)\n', ...
            records{k}, size(M, 1), size(C, 1), numel(r));
end
R = struct('name', {rname}, 'in_FPT', {rin}, 'fs', rfs, ...
           'out_FPT', {rout}, 'removed_index', {rrem});
save(fullfile(out, 'check_small_rr_real.mat'), '-struct', 'R', '-v7');
end


%% ------------------------------------------------------------- Sync_R_Peaks
function gen_sync_r_peaks(root, out)
%   Takes a CELL of per-channel N x 13 tables and votes their column 6 together.
%   Carries B3: unlike both siblings (Sync_Beats.m:158, Sync_Channels.m:161) it
%   has no isempty(M) guard, so it dies at :123 on sort(M(:,6)) when no beat
%   clears the vote. That throw is already pinned in crash/B3_sync_r_peaks_empty.
records = {'example10s', 'mitdb__106', 'mitdb__200', 'qtdb__sel104', ...
           'ptbxl__records500_00000_00001_hr', 'incartdb__I01'};

for k = 1:numel(records)
    rec = records{k};
    if strcmp(rec, 'example10s')
        L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
        sig = double(L.signal(1:10000, :)); fs = 1000;
    elseif exist(fullfile(root, 'data', 'mat', [rec '.mat']), 'file')
        L = load(fullfile(root, 'data', 'mat', [rec '.mat']));
        sig = double(L.signal); fs = double(L.fs);
    else
        L = load(fullfile(root, 'data', 'snippets', [rec '.mat']));
        sig = double(L.signal); fs = double(L.fs);
    end

    f = ECG_High_Low_Filter(sig, fs, 1, 40);
    f = Notch_Filter(f, fs, 50, 1);
    f = Isoline_Correction(f);

    nch = size(f, 2);
    FPT_Cell = cell(nch, 1);
    for c = 1:nch; FPT_Cell{c} = QRS_Detection(f(:, c), fs); end

    [FPT_Synced, FPT_Cell_Synced] = Sync_R_Peaks(FPT_Cell, fs);

    S = struct('fs', fs, 'nleads', nch, 'n', size(f, 1));
    for c = 1:nch
        S.(sprintf('in_FPT_Cell_%02d', c))  = FPT_Cell{c};
        S.(sprintf('out_FPT_Cell_%02d', c)) = FPT_Cell_Synced{c};
    end
    S.out_FPT_Synced = FPT_Synced;
    save(fullfile(out, ['sync_r_peaks__' rec '.mat']), '-struct', 'S', '-v7');
    fprintf('  Sync_R_Peaks %-32s %2d leads -> %3d synced beats\n', ...
            rec, nch, size(FPT_Synced, 1));
end

% The single-channel early return (:46-51): returns FPT_Cell{1} verbatim and --
% unlike every other path -- never calls Check_Small_RR at all. Preserve that.
L = load(fullfile(root, 'data', 'mat', 'mitdb__106.mat'));
sig = double(L.signal); fs = double(L.fs);
f = Isoline_Correction(Notch_Filter(ECG_High_Low_Filter(sig, fs, 1, 40), fs, 50, 1));
one = {QRS_Detection(f(:, 1), fs)};
[FS1, FC1] = Sync_R_Peaks(one, fs);
E = struct('fs', fs, 'in_FPT_Cell_01', one{1}, ...
           'out_FPT_Synced', FS1, 'out_FPT_Cell_01', FC1{1});
save(fullfile(out, 'sync_r_peaks__single_channel.mat'), '-struct', 'E', '-v7');
fprintf('  Sync_R_Peaks single-channel early return: %d beats, Check_Small_RR skipped\n', ...
        size(FS1, 1));

% ...and the case that PROVES the skip. The golden above cannot: a per-lead FPT
% comes out of QRS_Detection, which already strips short RRs at its own :475, so
% it has none left for Check_Small_RR to have removed and "nothing was removed"
% is vacuously true. Hand the single-channel path a table that DOES carry a
% sub-250 ms interval. Every other path would delete a beat; this one must not.
short = zeros(5, 13);
short(:, 6) = [1000; 1100; 1900; 2700; 3500];   % RR(1) = 100 ms at 1 kHz
[FS2, FC2] = Sync_R_Peaks({short}, 1000);
V = struct('fs', 1000, 'in_FPT_Cell_01', short, ...
           'out_FPT_Synced', FS2, 'out_FPT_Cell_01', FC2{1});
save(fullfile(out, 'sync_r_peaks__single_channel_short_rr.mat'), '-struct', 'V', '-v7');
fprintf('  Sync_R_Peaks single-channel w/ a 100 ms RR: %d beats in, %d out (%s)\n', ...
        size(short, 1), size(FS2, 1), ...
        ternary(size(FS2, 1) == size(short, 1), 'kept -- Check_Small_RR skipped', ...
                'PRUNED -- the early return does NOT skip it'));
end


function s = ternary(cond, a, b)
if cond; s = a; else; s = b; end
end


%% ---------------------------------------------------------- the FPT sentinels
function gen_fpt_sentinels(root, out)
%   Two goldens that exist ONLY because the trial licence is still alive.
%
%   1. A QRS-only FPT. Annotate_ECG_Multi(...,'QRS') leaves columns 1-3 and 9-12
%      as the 0 "not detected" sentinel. Stage 3's gate item 3 asserts exactly
%      this table round-trips with every one of those cells still reported as
%      missing -- and it does not exist anywhere on disk.
%
%   2. An FPT that genuinely CONTAINS NaN. T_Detection.m:393-394 initialises
%      TON/TOFF to nan(...) and writes them into columns 10 and 12 at :518-520;
%      beats whose refinement window overran keep the NaN. (And :524's guard is
%      `all(FPT(:,10)~=0)` -- NaN ~= 0 is TRUE in MATLAB, so a NaN T-onset sails
%      through and :526 propagates it into column 9 as well.) Every committed FPT
%      golden is uint16, which structurally CANNOT carry a NaN, so the FAILED
%      sentinel is otherwise validated against nothing but synthetic tables.
L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
sig = double(L.signal(1:10000, :)); fs = 1000;
f = Isoline_Correction(Notch_Filter(ECG_High_Low_Filter(sig, fs, 1, 40), fs, 50, 1));

[FPT_QRS, Cell_QRS] = Annotate_ECG_Multi(f, fs, 'QRS');
Q = struct('fs', fs, 'nleads', size(f, 2), 'FPT_MultiChannel', FPT_QRS);
for c = 1:numel(Cell_QRS); Q.(sprintf('FPT_Cell_%02d', c)) = Cell_QRS{c}; end
save(fullfile(out, 'fpt_qrs_only.mat'), '-struct', 'Q', '-v7');
zero_cols = find(all(FPT_QRS == 0, 1));
fprintf('  FPT ''QRS'' mode: %d beats, all-zero columns = [%s]\n', ...
        size(FPT_QRS, 1), num2str(zero_cols));

% Hunt for a record whose T delineation actually leaves a NaN behind.
cands = {'mitdb__106', 'mitdb__107', 'mitdb__200', 'mitdb__203', 'mitdb__208', ...
         'mitdb__233', 'qtdb__sel49', 'qtdb__sel104', 'nstdb__118e06', ...
         'nstdb__118e00', 'edb__e0103'};
found = '';
for k = 1:numel(cands)
    p = fullfile(root, 'data', 'mat', [cands{k} '.mat']);
    if ~exist(p, 'file'); continue; end
    Lc = load(p); s = double(Lc.signal); fsc = double(Lc.fs);
    try
        fc = Isoline_Correction(Notch_Filter(ECG_High_Low_Filter(s, fsc, 1, 40), fsc, 50, 1));
        [FPT_all, Cell_all] = Annotate_ECG_Multi(fc, fsc);
        has = any(isnan(FPT_all(:)));
        for c = 1:numel(Cell_all); has = has || any(isnan(Cell_all{c}(:))); end
        if has
            N = struct('fs', fsc, 'record', cands{k}, 'nleads', size(fc, 2), ...
                       'FPT_MultiChannel', FPT_all);
            for c = 1:numel(Cell_all)
                N.(sprintf('FPT_Cell_%02d', c)) = Cell_all{c};
            end
            save(fullfile(out, 'fpt_with_nan.mat'), '-struct', 'N', '-v7');
            nan_cols = find(any(isnan(FPT_all), 1));
            fprintf('  FPT with NaN: %s -- NaN in columns [%s] of FPT_MultiChannel\n', ...
                    cands{k}, num2str(nan_cols));
            found = cands{k};
            break
        end
    catch ME
        fprintf('    (%s threw %s while hunting for NaN)\n', cands{k}, ME.identifier);
    end
end
if isempty(found)
    % Not fatal -- but say so loudly. After 2026-08-03 this can never be retried.
    warning('ECGdeli:stage3:noNaN', ...
            ['No corpus record produced a NaN FPT cell. The FAILED sentinel will ' ...
             'be validated against synthetic tables only, and the licence expires ' ...
             '2026-08-03.']);
end
end


%% -------------------------------------------------------------------- helpers
function M = voted_table(FPT_Cell, samplerate)
%VOTED_TABLE  Sync_R_Peaks.m:73-133, stopping short of its :137 Check_Small_RR.
%
%   Used ONLY to construct a realistic INPUT for the Check_Small_RR goldens. It
%   is never a reference output, so reimplementing it here cannot corrupt a
%   golden: the ground truth remains MATLAB's Check_Small_RR applied to the exact
%   table we ship alongside it.
N_Channels = length(FPT_Cell);
M = [];
Time_Limit = 100;
Voting_Threshhold = 1/2;
for n = 1:N_Channels
    comp_mat = zeros(size(FPT_Cell{n}, 1), N_Channels);
    pos_mat = comp_mat;
    samp_point_R_mat = comp_mat;
    for i = 1:size(FPT_Cell{n}, 1)
        for j = 1:N_Channels
            if isempty(FPT_Cell{j}); continue; end
            [Timedif, pos] = min(1000/samplerate * abs(FPT_Cell{n}(i, 6) - FPT_Cell{j}(:, 6)));
            if Timedif <= Time_Limit
                comp_mat(i, j) = 1;
                pos_mat(i, j) = pos;
                samp_point_R_mat(i, j) = FPT_Cell{j}(pos, 6);
            end
        end
        V = sum(comp_mat(i, :)) / N_Channels;
        if V >= Voting_Threshhold
            RPOS = round(median(samp_point_R_mat(i, comp_mat(i, :) == 1)));
            M = cat(1, M, [zeros(1, 5), RPOS, zeros(1, 7)]);
        end
    end
    for j = 1:N_Channels
        FPT_Cell{j}(pos_mat(pos_mat(:, j) > 0, j), :) = [];
    end
end
if isempty(M); M = zeros(0, 13); return; end
[~, ind] = sort(M(:, 6));  M = M(ind, :);
[~, ind] = unique(M(:, 6)); M = M(ind, :);
end


function S = probe(S, name, fn)
%PROBE  Record whatever FN does -- throw or not. Mirrors gen_crash_goldens.
try
    r = fn();
    S.([name '__threw']) = false;
    S.([name '__result']) = r;
    fprintf('    %-14s no throw\n', name);
catch ME
    S.([name '__threw']) = true;
    S.([name '__identifier']) = ME.identifier;
    S.([name '__message']) = ME.message;
    fprintf('    %-14s THROWS %s\n', name, ME.identifier);
end
end
