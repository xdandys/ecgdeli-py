function gen_stage7_goldens()
%GEN_STAGE7_GOLDENS  The T_Detection ground truth the 10 GB deep sweep CANNOT hold.
%
%   GROUND-TRUTH INVENTORY (audited per-variable against the 1849 banked
%   lead-records before a line of this file was written -- see PORTING-PLAN E28/E29,
%   which exist because "the deep sweep covers it" was false for Stage 6):
%
%     COMPLETE, free, no MATLAB needed:
%       Dx/Dx1/Dx2, lvl, signal_prefiltered (= T's own raw input), intervalSigmoid,
%       TPOS_vector, isoPosition, signum, MP/SP/Ind_QRS_normal/SCORE/Thl1,
%       Th11..ThS22, T_type, TPEAK_vector, TON_vector/TOFF_vector/TON/TOFF, and the
%       final FPT (via @exit, which was declared with no varlist and therefore
%       snapshots all 83 locals). That is the whole function, 1849 times over.
%
%     USELESS, and each one changes something:
%       `signal`     @wavelet  -- post-Remove_PQRS AND post-filter AND post-baseline.
%       `zerocrossings`,`diffiso` -- loop-carried; only the LAST beat survives.
%       `TPEAK_vector` @mpsp   -- all zeros; banked before the loop that fills it.
%       `dIso`       @isopos   -- ABSENT FROM ALL 1849 FILES. It is assigned only
%                                inside B19's repair loop, so B19 NEVER EXECUTES
%                                ANYWHERE ON THE CORPUS. Measured, not assumed:
%                                isoPosition raw == repaired on 1849/1849.
%
%   So the corpus, however large, is blind to B13 and B19 -- and to every
%   degenerate-FPT door. That is what this file buys, and it is the last chance:
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. After that nothing here
%   can be re-run and any branch still lacking a fixture loses its ground truth
%   permanently.
%
%   THE RULE (PORTING-PLAN E11): a golden must satisfy y == f(x) for the x it
%   SHIPS. Every case below saves its own input. That is not pedantry -- Stage 0's
%   B15 crash golden shipped an exception and NO INPUT, and its input came from
%   MATLAB `resample`, which is not in compat. The port could never have
%   reproduced it. Group A repairs that.
%
%   THE DOOR (the audit's sharpest finding): FPT column 4 (QRS onset) is policed by
%   NOTHING. `Check_Small_RR` polices column 6. But T_Detection's isoline k-loop at
%   :171 runs over abs(FPT(i-1,4)-FPT(i,4)), and its :151 window is measured from
%   column 4 as well. A caller-supplied FPT -- legal, and reachable through
%   Annotate_ECG_Multi(...,'T') -- with R peaks 400 samples apart and QRS onsets 10
%   apart is physiologically absurd and perfectly well-typed. It is the only key
%   that opens B13, B19 and two unregistered crashes. A signal-domain fixture
%   cannot: `:67` low-passes at 20 Hz, capping zero-crossing density at ~40/s,
%   and over 26,725 corpus beats the closest approach to B13 firing is -54 samples.

%   THE FIXTURES RUN ON THE INSTRUMENTED TREE. A fixture that does not assert it
%   reached the branch it was written for is decoration (Stage 4's B33: two
%   fixtures written to prove a crash path did not reach it). T_Detection returns
%   only FPT, so from the outside there is no way to see whether `isoPosition` ever
%   went NaN. Running against `instr` fires the nine checkpoints, and each fixture
%   banks the small vectors -- isoPosition raw AND repaired, dIso, zerocrossings,
%   T_type, Ind_QRS_normal -- that PROVE it. (Dx is deliberately not banked: it is
%   ~700 KB per fixture and the deep sweep already has it 1849 times.)

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage7');
if ~exist(out, 'dir'); mkdir(out); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'instr'));
addpath(fullfile(root, 'build', 'matlab', 'rig'));
rehash;

fprintf('gen_stage7_goldens: T_Detection -- the branches no record reaches\n');

% Every synthetic in groups B and C is driven by the SAME base signal (only the FPT
% differs -- that is the whole point of the column-4 door). Bank it ONCE and have
% the fixtures name it. Seven byte-identical copies of a 20k-sample array is waste,
% not fidelity, and it is what pushed the committed tree over `make check-size`.
% E11 is satisfied either way: the x is still committed, exact, and beside the y.
[sig0, fs0] = base_signal(root);
Sb = struct('signal', sig0, 'fs', fs0, ...
            'note', 'the shared x for every synth__* fixture; see signal_ref');
save(fullfile(out, 'base_signal.mat'), '-struct', 'Sb', '-v7');

gen_matlab_semantics(out);        % D -- scalar semantics; the most irreplaceable
gen_crashes(root, out);           % A -- B15 re-banked WITH its input, + 3 new throws
gen_column4_family(root, out);    % B -- B13 and B19, through the unpoliced column
gen_degenerate_fpt(root, out);    % C -- 1/2/3 beats: the T_type = NaN doors
gen_tier1_units(root, out);       % E -- committed regression net on real leads
gen_qrst_endtoend(root, out);     % F -- Annotate_ECG_Multi(...,'QRST'), both outputs

fprintf('gen_stage7_goldens: done -> %s\n', out);
end


% =========================================================================
% F -- the end-to-end 'QRST' path.
%
% The Tier-3 broad sweep runs Annotate_ECG_Multi with the DEFAULT flag, which is 'all' --
% so it includes P_Detection and cannot gate 'QRST' until Stage 8. This buys the missing
% gate while the licence lives.
%
% FOUR records, not one, and the reason is erratum E24: Stage 5's gate named the single
% 12-lead record that CANNOT see B35 (the fabricated cross-channel median row), because on
% a clean 12-lead every lead sees every beat. The 2-lead records at 250/360 Hz are where the
% leads actually disagree -- and Sync_Beats runs TWICE on this path, before and after
% T_Detection, so a fabricated row feeds the T detector on one lead and not another.
% =========================================================================
function gen_qrst_endtoend(root, out)
recs = {'mitdb__106', 'qtdb__sel104', 'incartdb__I01', 'ptbxl__records500_00000_00001_hr'};
for r = 1:numel(recs)
    try
        [raw, fs] = load_record(root, recs{r});
    catch
        fprintf('  qrst %-34s skip (not fetched)\n', recs{r});
        continue
    end
    x = raw(1:min(round(5 * fs), size(raw, 1)), :);       % CUT FIRST (E11), then filter
    x = ECG_High_Low_Filter(x, fs, 1, 40);
    x = Notch_Filter(x, fs, 50, 1);
    x = Isoline_Correction(x);

    S = struct('fs', fs, 'signal', x, 'record', recs{r});
    try
        [MC, Cell] = Annotate_ECG_Multi(x, fs, 'QRST');
        S.threw = false;
        S.FPT_MultiChannel = MC;
        for k = 1:numel(Cell)
            S.(sprintf('FPT_Cell_%02d', k)) = Cell{k};
        end
        S.nleads = numel(Cell);
        fprintf('  qrst %-34s %2d leads, %3d beats @%4d Hz\n', ...
                recs{r}, numel(Cell), size(MC, 1), fs);
    catch ME
        S.threw = true; S.identifier = ME.identifier; S.message = ME.message;
        fprintf('  qrst %-34s THROWS %s\n', recs{r}, ME.identifier);
    end
    save(fullfile(out, sprintf('qrst__%s.mat', recs{r})), '-struct', 'S', '-v7');
end
end


% =========================================================================
% D -- MATLAB scalar semantics.
%
% Six lines of MATLAB, and after 2026-08-03 they are unobtainable at any price.
% Every one of them decides a T_Detection branch:
%   median(zeros(0,1))     -> B23. The ENTIRE mechanism: `:253` takes the median of
%                             an IQR selection that is empty on 178/1849 leads.
%   quantile(zeros(0,1),p) -> Th11..ThS22 on those same 178.
%   sign(NaN)              -> what makes T_type NaN rather than an error.
%   NaN ~= 0               -> `:524`'s L-point guard passes on a NaN T-onset (E16).
%   nanmean([NaN NaN])     -> `:508` at beat 1, where TOFF_vector is still all-NaN.
%   length(<matrix>)       -> `:419`'s bound is max(size), not numel.
% =========================================================================
function gen_matlab_semantics(out)
S = struct();

S.median_empty_col   = median(zeros(0, 1));      % NaN, silently
S.median_empty_2col  = median(zeros(0, 2));      % 1x0
S.median_nan_propagates = median([NaN 1 2]);     % NaN -- median does NOT omit
S.quantile_empty     = quantile(zeros(0, 1), 0.25);
S.mean_empty         = mean(zeros(0, 1));        % NaN
S.std_empty          = std(zeros(0, 1));         % NaN
S.std_single         = std(7);                   % 0, not NaN
S.sign_nan           = sign(NaN);                % NaN -- hence T_type = NaN
S.nan_ne_zero        = double(NaN ~= 0);         % 1 -- E16's whole mechanism
S.all_nan_ne_zero    = double(all([NaN 1] ~= 0));% 1
S.nanmean_all_nan    = nanmean([NaN NaN]);       % NaN, with a warning
S.length_matrix      = length(zeros(3, 7));      % 7 -- max(size), not numel
S.empty_range_2_1    = 2:1:1;                    % 1x0
S.round_half_away    = [round(2.5) round(-2.5) round(0.5)];
S.nan_gt_zero        = double(NaN > 0);          % 0 -- so `if T_type>0` is FALSE

% `:322`/`:361` read mean(TPEAK_vector(1:i-1)-FPT(1:i-1,6)) -- a prefix mean over a
% fully-assigned prefix. `:508` reads nanmean(TOFF_vector-TPEAK_vector) where
% TOFF_vector is NaN-initialised. The PORTING-PLAN calls both "partially-filled,
% zero-initialised". That is wrong for :508 and the difference is load-bearing: a
% port that pre-fills TOFF_vector with zeros gets a mean over the whole array.
S.prefix_mean_nan_init = nanmean([1 2 NaN NaN]); % 1.5 -- the trailing NaNs vanish
S.prefix_mean_zero_init = mean([1 2 0 0]);       % 0.75 -- what the wrong port gets

save(fullfile(out, 'matlab_semantics.mat'), '-struct', 'S', '-v7');
fprintf('  matlab_semantics            %d probes\n', numel(fieldnames(S)));
end


% =========================================================================
% A -- The crash paths. Three are unregistered; one is a repair.
% =========================================================================
function gen_crashes(root, out)
[sig, fs] = base_signal(root);

% -- B15, RE-BANKED WITH ITS INPUT. `T_Detection.m:478` hardcodes Dx(...,5) where
%    lvl is meant. At fs=200, x = max(floor(log2(200/2/7))+1,1) = 4, so Dx has four
%    columns and column 5 is out of bounds.
%
%    The Stage-0 golden (tests/goldens/crash/B15_low_samplerate.npz) banked the
%    MException and NOT the signal -- and produced its input with MATLAB
%    `resample`, which compat does not implement. The port therefore could not
%    construct the input, could not take the branch, and could not be tested
%    against the throw. A crash golden whose input is unreproducible is decoration.
%    E11, live in the tree since Stage 0.
%
%    AND THE REGISTER IS WRONG ABOUT IT. "Crashes for fs < 224 Hz" is an over-claim.
%    `:478` is guarded by a SHORT-CIRCUIT chain --
%        length(loco_on_lvl)>1 && signal(TPEAK_vector(i))<iso && (Dx(...,5)>iso || ...)
%    -- so the out-of-bounds column is only ever READ if some beat has more than one
%    WT on-peak AND a T peak below the isoline. Measured at fs=200 on the bundled
%    record: it throws on 9 of the 12 leads and DOES NOT THROW on aVL, V2, V3. A
%    12-second slice of lead I does not throw either; the full 115 s does.
%    So we bank BOTH: the throw, and a negative control on a lead that cannot
%    reach it. A port that raises unconditionally below 224 Hz is wrong, and only
%    the negative control can catch that.
%
%    Resample FIRST, detect SECOND -- so the FPT is f(the signal we ship).
%    Find the SHORTEST prefix that still reaches `:478`, and ship that. A fixture carrying
%    115 s of signal to demonstrate a branch that fires in the first few beats is not a
%    better fixture, it is a bigger one -- and the committed tree has a hard size gate.
%    The search is also the measurement: it says how much signal B15 actually needs.
nmin = 0;
for n = 2000:1000:23040
    x = resample(full_lead(root, 1), 200, 1000);
    if n > numel(x); break; end
    x = x(1:n);
    try
        T_Detection(x, 200, QRS_Detection(x, 200));
    catch
        nmin = n; break;
    end
end
if nmin == 0
    error('gen_stage7:b15_unreachable', 'no prefix of lead I reaches :478 -- re-check B15');
end
fprintf('  b15 shortest prefix that reaches :478: %d samples (%.0f s @200 Hz)\n', ...
        nmin, nmin / 200);

leadnames = {'I', 'aVL'};      % lead 1 reaches :478; aVL cannot. Both are the golden.
leadnums  = [1, 5];
for q = 1:2
    x200   = resample(full_lead(root, leadnums(q)), 200, 1000);
    x200   = x200(1:nmin);           % same length for both -- a fair negative control
    FPT200 = QRS_Detection(x200, 200);
    S = struct('fs', 200, 'signal', x200, 'FPT', FPT200, 'lead', leadnums(q), ...
               'note', 'B15: Dx(...,5) read with only 4 wavelet levels -- IF :478 is reached');
    S = tprobe(S, 'b15', @() T_Detection(x200, 200, FPT200));
    save(fullfile(out, sprintf('crash__b15_fs200_%s.mat', leadnames{q})), '-struct', 'S', '-v7');
end

% -- NEW. `:150-155`: the guard asks "is there a full second before this beat?" and
%    its fallback then takes HALF a second without re-asking:
%        if FPT(i,4)-1*samplerate<1
%            signum{i}=sign(Dx(FPT(i,4)-round(0.5*samplerate):FPT(i,4),x));
%    So any beat whose QRS ONSET is <= round(0.5*fs), reached through the gap
%    branch at :149, indexes Dx from a non-positive row. Unregistered.
FPT = qrs_like(fs, [1000 5000 7000 9000 11000]);
FPT(2, 4) = 100;                         % onset 100 with R at 5000: legal, unpoliced
S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, ...
           'note', ':151 half-second window is not bounds-checked (onset <= 0.5*fs)');
S = tprobe(S, 'half_second_window', @() T_Detection(sig, fs, FPT));
save(fullfile(out, 'crash__half_second_window.mat'), '-struct', 'S', '-v7');

% -- NEW. `:306`: a SINGLE-BEAT FPT makes isoPosition = nan(0,1) (the :148 loop
%    never runs), and then `iso = signal_prefiltered(isoPosition(i))` indexes an
%    empty vector. Unlike B41, NOTHING upstream pre-empts it -- Remove_PQRS has no
%    Poincare block and no <3-beat throw. T_Detection is public AND reachable via
%    Annotate_ECG_Multi(...,'T') with a caller's FPT.
FPT1 = qrs_like(fs, 5000);
S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT1, ...
           'note', ':306 signal_prefiltered(isoPosition(1)) on a 0x1 isoPosition');
S = tprobe(S, 'one_beat', @() T_Detection(sig, fs, FPT1));
save(fullfile(out, 'crash__one_beat.mat'), '-struct', 'S', '-v7');

% -- NEW. `:171`+`:178`: when two consecutive QRS ONSETS are EQUAL, the k-loop
%    `for k=1:abs(FPT(i-1,4)-FPT(i,4))` is `1:0` and never runs. On the first
%    isoline iteration nothing has ever assigned `zerocrossings`, so `:178`'s
%    find(zerocrossings) hits an undefined variable. This is B13's mechanism
%    (the variable is loop-carried, never cleared) wearing its other face: at
%    i==2 there is no stale value to inherit, so instead of corrupting the answer
%    it throws.
FPTe = qrs_like(fs, [2000 4000 6000 8000]);
FPTe(2, 4) = FPTe(1, 4);                 % equal onsets => the k-loop is 1:0
S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPTe, ...
           'note', ':178 find(zerocrossings) with zerocrossings never assigned');
S = tprobe(S, 'equal_onsets', @() T_Detection(sig, fs, FPTe));
save(fullfile(out, 'crash__equal_onsets.mat'), '-struct', 'S', '-v7');
end


% =========================================================================
% B -- B13 and B19, through FPT column 4.
%
% B13: `zerocrossings` is never cleared between beats. Beat i overwrites only
%      elements 1..len(signum{i})-1; if the PREVIOUS beat's vector was longer, the
%      tail survives -- and after `:165`/`:167`/`:178` that tail holds ABSOLUTE
%      SAMPLE POSITIONS, which are large positive integers, so find() reports them
%      as crossings and `:186`'s min(diffiso) can select one.
%      Corpus: 0 of 1849 leads. Closest approach -54 samples over 26,725 beats.
%      Here: a long onset gap (beat 2) followed by a short one (beat 3).
%
% B19: the NaN-repair loop DELETES isoPosition(1) instead of repairing it, which
%      SHIFTS the array and desynchronises every downstream isoPosition(i-1).
%      isoPosition is NaN only when `:180`'s ~isempty(zerocrossings) is false, i.e.
%      when find() over the mask is empty -- no sign change in the window. A tiny
%      onset gap over a monotone stretch of Dx does exactly that.
%      Corpus: 0 of 1849. `dIso` is in none of the 1849 banked files.
% =========================================================================
function gen_column4_family(root, out)
[sig, fs] = base_signal(root);

Dxi = isoline_wt(sig, fs);               % the exact column `:151`/`:170` read

% B13 -- beat i-1 gets a LONG onset window (many crossings), beat i a SHORT one.
% Beat i's k-loop overwrites only elements 1..K of `zerocrossings`; if beat i-1
% found more than K crossings, the tail survives -- and after `:178` those entries
% hold ABSOLUTE SAMPLE POSITIONS, which are large positive integers. find() then
% reports their indices, `:178` adds the offset again, and `:186`'s min(diffiso)
% can select one. Derived, not guessed: pick the long window first, COUNT the
% crossings it actually produces, then size the short window strictly below that.
long_a = 1000; long_b = 3500;                       % 2500 samples of onset window
ncross = count_crossings(Dxi, long_a, long_b);
K      = max(4, floor(ncross / 4));                 % strictly < ncross => tail survives
FPT = qrs_like(fs, [1000 4000 7000 10000 13000]);
FPT(2, 4) = long_a;  FPT(3, 4) = long_b;            % beat 3: a long mask
FPT(4, 4) = long_b + K;                             % beat 4: K elements => tail of ncross-K
S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, 'ncross_prev', ncross, 'K', K, ...
           'note', 'B13: beat 3 finds ncross crossings; beat 4 overwrites only K of them');
S = tprobe(S, 'b13', @() T_Detection(sig, fs, FPT));
save(fullfile(out, 'synth__b13_stale_tail.mat'), '-struct', 'S', '-v7');
fprintf('     (B13: beat 3 found %d crossings, beat 4 overwrites %d -> %d stale)\n', ...
        ncross, K, ncross - K);

% B19, door 1 -- isoPosition(1) NaN => `:199` does isoPosition(1)=[] => the array
% SHRINKS by one and every later isoPosition(i-1) reads the WRONG beat's isoline.
% NaN requires find(zerocrossings) to be EMPTY, i.e. an onset window with no sign
% change at all. Three guessed windows all contained one; this one is searched for.
p = find_flat_run(Dxi, 1200, 1900, 3);
FPT = qrs_like(fs, [1000 4000 7000 10000 13000]);
FPT(1, 4) = p;  FPT(2, 4) = p + 3;       % a sign-stable window => no crossing => NaN
S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, 'flat_at', p, ...
           'note', 'B19 door 1: isoPosition(1) is NaN -> :199 DELETES it -> array shifts');
S = tprobe(S, 'b19_first', @() T_Detection(sig, fs, FPT));
save(fullfile(out, 'synth__b19_delete_first.mat'), '-struct', 'S', '-v7');

% B19, door 2 -- NaN anywhere but the HEAD => the `else` arm at `:201-202` runs and
% `dIso` is assigned. That variable has NEVER been observed by anything: it is
% absent from all 1849 banked corpus lead-records. This fixture is the only
% observation of B19's repair arithmetic that will ever exist.
%
% Harder than door 1, and the reason is B13. A mid-array NaN needs find() to come
% back empty, which needs BOTH (a) no sign change in this beat's onset window AND
% (b) no STALE TAIL from the previous beat -- because the leftover entries are
% nonzero and find() reports them. Door 1 is easy precisely because beat 2 has no
% predecessor to inherit from. So the two bugs are entangled: B13 actively HIDES
% B19. Search the pair jointly rather than guessing either.
[o3, o4] = find_mid_nan_onsets(Dxi, [1000 4000 7000 10000 13000 16000], fs);
FPT = qrs_like(fs, [1000 4000 7000 10000 13000 16000]);
FPT(3, 4) = o3;  FPT(4, 4) = o4;         % NaN lands at isoPosition(3), not (1)
S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, 'onset3', o3, 'onset4', o4, ...
           'note', 'B19 door 2: NaN mid-array -> the :201-202 dIso interpolation fires');
S = tprobe(S, 'b19_mid', @() T_Detection(sig, fs, FPT));
save(fullfile(out, 'synth__b19_interpolate.mat'), '-struct', 'S', '-v7');
end


% =========================================================================
% C -- Degenerate FPTs: the T_type = NaN doors (B23).
%
% MEASURED on the corpus: T_type is NaN on 178 of 1849 leads, and 178/178 reach it
% through the `(2:end-1)` TRIM at `:220`, 0/178 through the author's own
% `length(Ind_QRS_normal)<2` fallback at `:217`. The guard tests the length BEFORE
% the trim that empties it. That is the bug, and the one-token fix (test the
% post-trim length) makes the author's already-written fallback fire on exactly
% those 178 leads. It is an in-file borrow.
%
% (The plan's original idea -- borrow Check_T_Wave.m:143's isempty(MP_plus) guard --
% is a NO-OP: MP is 0x2 on all 178, so the guard's fallback median(MP(:,1)) is NaN
% again. Check_T_Wave's guard is a fourth unreachable block, next to B14/B24/B2.
% `mp_empty` below is the probe that proves it; run it before believing any fix.)
% =========================================================================
function gen_degenerate_fpt(root, out)
[sig, fs] = base_signal(root);

% The Check_T_Wave "fix" that isn't -- three lines, and it kills a design.
S = struct('note', 'Check_T_Wave.m:143 guard on an empty MP: still NaN');
MP = zeros(0, 2);
S.Th11        = quantile(MP(:, 1), 0.25);
S.MP_plus     = MP(MP(:, 1) >= S.Th11, 1);
S.is_empty    = double(isempty(S.MP_plus));
S.fallback    = median(MP(:, 1));                 % <- NaN. The guard rescues nothing.
S.T_type_via_guard = sign(median(MP(:, 1)) + median(MP(:, 2)));
save(fullfile(out, 'semantics__b23_guard_is_a_noop.mat'), '-struct', 'S', '-v7');
fprintf('  b23_guard_is_a_noop        fallback = %g (NaN => the borrow is a no-op)\n', S.fallback);

% N = 2 and N = 3: RR yields X with < 2 rows, so Ind_QRS_normal is empty either way
% and MP is 0x2 -> T_type = NaN -> `if T_type>0` is FALSE -> every beat silently
% takes the NEGATIVE-T arm of the cascade. Not a throw. Worse than a throw.
for n = [2 3 4 5]
    FPT = qrs_like(fs, 1000 * (1:n));
    S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, 'nbeats', n, ...
               'note', sprintf('%d-beat FPT: does Ind_QRS_normal survive the trim?', n));
    S = tprobe(S, 'run', @() T_Detection(sig, fs, FPT));
    save(fullfile(out, sprintf('synth__nbeats%d.mat', n)), '-struct', 'S', '-v7');
end
end


% =========================================================================
% E -- Tier-1 committed regression net: T_Detection on real leads.
%
% Cut to 5 s BEFORE filtering. Slicing a filtered signal ships an x for which
% y ~= f(x) -- that is E11, and it cost Stage 2 a day.
% Lead 4 is aVR, where the T wave inverts: it is the only lead that separates the
% T_type>0 cascade from the T_type<=0 one.
% =========================================================================
function gen_tier1_units(root, out)
recs = {'example10s', 'mitdb__106', 'incartdb__I01', 'qtdb__sel104'};
for r = 1:numel(recs)
    try
        [raw, fs] = load_record(root, recs{r});
    catch
        fprintf('  tier1 %-24s skip (not fetched)\n', recs{r});
        continue
    end
    nlead = size(raw, 2);
    for lead = unique([1 min(4, nlead)])
        x = raw(1:min(round(5 * fs), size(raw, 1)), lead);   % CUT FIRST
        x = ECG_High_Low_Filter(x, fs, 1, 40);               % then filter
        x = Isoline_Correction(x);
        FPT = QRS_Detection(x, fs);
        if size(FPT, 1) < 2; continue; end
        S = struct('fs', fs, 'signal', x, 'FPT', FPT, 'record', recs{r}, 'lead', lead);
        S = tprobe(S, 'run', @() T_Detection(x, fs, FPT));
        save(fullfile(out, sprintf('t1__%s__lead%02d.mat', recs{r}, lead)), ...
             '-struct', 'S', '-v7');
        fprintf('  tier1 %-24s lead %2d  %d beats @%4d Hz\n', recs{r}, lead, size(FPT,1), fs);
    end
end
end


% =========================================================================
% helpers
% =========================================================================
function S = tprobe(S, name, fn)
%TPROBE  Run FN under armed checkpoints and bank the result, the throw, and the
%   PROOF that the fixture reached its branch.
%
%   Unlike gen_crash_goldens' probe(), this one keeps the result: these fixtures are
%   tiny and the returned FPT *is* the golden. And it flushes the checkpoints even
%   when the call throws -- a fixture that dies at `:308` still banked `isoPosition`
%   at `:196`, and that is exactly the evidence needed to tell "reached the branch
%   and then crashed" from "crashed on the way to the branch".
tmp = tempname;
ECGDELI_CKPT_BEGIN(tmp);
try
    FPT_out = fn();
    S.([name '__threw']) = false;
    S.([name '__FPT'])   = FPT_out;
    fprintf('  %-26s ok     (%d beats)', name, size(FPT_out, 1));
catch ME
    S.([name '__threw'])      = true;
    S.([name '__identifier']) = ME.identifier;
    S.([name '__message'])    = ME.message;
    S.([name '__stack_name']) = {ME.stack.name};
    S.([name '__stack_line']) = [ME.stack.line];
    % These fixtures run on the INSTRUMENTED tree, so ME.stack.line counts the
    % injected ECGDELI_CKPT lines. PARITY, the register and the port all cite
    % PRISTINE lines. Bank both -- a golden that silently reports a line number from
    % a tree the port has never seen is exactly the kind of quiet lie that costs a
    % day (cf. E13/E19, where three crash goldens held the right line and nobody
    % read it, and the register stayed wrong for four stages).
    S.([name '__stack_line_pristine']) = arrayfun( ...
        @(L) to_pristine_line(L, ME.stack(1).name), [ME.stack.line]);
    fprintf('  %-26s THROWS %s at %s:%d (pristine :%d)', name, ME.identifier, ...
            ME.stack(1).name, ME.stack(1).line, ...
            to_pristine_line(ME.stack(1).line, ME.stack(1).name));
end
try; ECGDELI_CKPT_FLUSH(); catch; end
S = harvest(S, name, tmp);
fprintf('\n');
if exist(tmp, 'dir'); rmdir(tmp, 's'); end
end

function L = to_pristine_line(L, fname)
%TO_PRISTINE_LINE  Undo the instrumenter's line shift.
%   instrument.py only ever INSERTS whole lines (gate G-instr-1 proves it: stripping
%   them reproduces the pristine tree byte-for-byte), so the FORWARD map is exact:
%       instr(p) = p + #{sites s : s < p}
%   and this is its inverse. The site lines below are T_Detection's, from checkpoints.toml.
%
%   FIXED IN STAGE 8. This used to compute `L - sum(sites < L)`, which compares a
%   PRISTINE site number against an INSTRUMENTED line number -- two different coordinate
%   systems -- and silently miscounts by one whenever the throw lands in the window just
%   below a site. None of Stage 7's four crash lines happened to fall in such a window, so
%   it shipped correct answers for the wrong reason. Stage 8's flat-lead crash does fall
%   in one, and the old formula reported :328 for a throw that is really at :329 -- a
%   different line, with a different meaning. Solve the inverse properly.
if ~strcmp(fname, 'T_Detection'); return; end
sites = [107 141 193 204 242 264 390 515 534];
p = L;
for it = 1:6
    pnew = L - sum(sites < p);
    if pnew == p; break; end
    p = pnew;
end
L = p;
end

function S = harvest(S, name, ckptdir)
%HARVEST  Copy the SMALL checkpoint variables into the fixture, and say which
%   branch-proving ones actually appeared.
%
%   `dIso` is the sharpest of them: it exists ONLY inside B19's repair loop, so its
%   presence in a file is a one-bit proof that the loop ran. It is absent from all
%   1849 corpus lead-records. If it is absent here too, the fixture failed and must
%   be retuned -- loudly, not silently.
want = {'isoPosition', 'zerocrossings', 'dIso', 'correctionIsoPos', 'diffiso', ...
        'T_type', 'Ind_QRS_normal', 'TPOS_vector', 'TPEAK_vector', ...
        'TON_vector', 'TOFF_vector', 'MP', 'SP', 'lvl', 'x', 'next'};
tags = {'wavelet', 'tpos', 'isopos_raw', 'isopos', 'mpsp', 'ttype', 'tpeak', 'delineate'};
got = {};
for t = 1:numel(tags)
    f = fullfile(ckptdir, ['T_Detection__' tags{t} '.mat']);
    if ~exist(f, 'file'); continue; end
    C = load(f);
    for w = 1:numel(want)
        if isfield(C, want{w})
            S.([name '__' tags{t} '__' want{w}]) = C.(want{w});
            if any(strcmp(want{w}, {'dIso', 'zerocrossings', 'isoPosition', 'T_type'}))
                got{end+1} = [tags{t} '.' want{w}]; %#ok<AGROW>
            end
        end
    end
end
if any(contains(got, 'dIso'))
    fprintf('   [B19 REPAIR LOOP RAN -- dIso exists]');
end
end

function FPT = qrs_like(fs, rpeaks)
%QRS_LIKE  A plausible QRS-only FPT (columns 4-8) for the given R peaks.
%   Columns 1-3 and 9-13 stay 0 -- ECGdeli's "not detected" sentinel, which is what
%   T_Detection is always handed in the real pipeline.
rpeaks = rpeaks(:);
n = numel(rpeaks);
FPT = zeros(n, 13);
FPT(:, 4) = rpeaks - round(0.03 * fs);   % QRS onset
FPT(:, 5) = rpeaks - round(0.02 * fs);   % Q
FPT(:, 6) = rpeaks;                      % R
FPT(:, 7) = rpeaks + round(0.02 * fs);   % S
FPT(:, 8) = rpeaks + round(0.03 * fs);   % QRS offset
end

function [Dxi, xiso] = isoline_wt(sig, fs)
%ISOLINE_WT  The exact Dx column the isoline loop reads: T_Detection :74-107 + :144.
%   Reproduced here so the fixtures can be DERIVED from the data instead of guessed.
%   Three hand-guessed attempts at B19 all missed -- every window I picked happened
%   to contain a sign change, and `correctionIsoPos` came back empty every time.
%   A fixture you cannot prove reaches its branch is not a fixture (Stage 4, B33).
%
%   NOTE the two x's: `:77` computes the SWT depth (7 at 1 kHz) and `:144`
%   OVERWRITES x with floor(log2(fs/2/7))-1 = 5. The isoline loop reads column 5,
%   NOT the level everything else uses.
sig = double(sig(:));
xdep = max(floor(log2(fs/2/7)) + 1, 1);
if log2(length(sig)) == nextpow2(length(sig))
    l = 2^(nextpow2(length(sig)) + 1);
else
    l = 2^nextpow2(length(sig));
end
l1 = floor((l - length(sig)) / 2);
l2 = l - length(sig) - l1;
ecg_w = wextend(1, 'sp0', sig,   l1, 'r');
ecg_w = wextend(1, 'sp0', ecg_w, l2, 'l');
[~, swd1] = swt(ecg_w, xdep, 'rbio3.3');
t = length(ecg_w):-1:1;
[~, swd2] = swt(ecg_w(t), xdep, 'rbio3.3');
Dx1 = nan(length(sig), xdep);  Dx2 = nan(length(sig), xdep);
for lv = 1:xdep
    a = swd1(lv, :)';           Dx1(:, lv) = a(l2+1:end-l1);
    b = swd2(lv, :)';  b = b(t); Dx2(:, lv) = b(l2+1:end-l1);
end
Dx   = -(Dx1 + Dx2);
xiso = floor(log2(fs / 2 / 7)) - 1;     % :144 -- the OVERWRITE
Dxi  = Dx(:, xiso);
end

function p = find_flat_run(Dxi, lo, hi, want)
%FIND_FLAT_RUN  First p in [lo,hi] where sign(Dxi(p:p+want)) never flips.
%   B19 needs `find(zerocrossings)` to come back EMPTY, i.e. a window of the isoline
%   Dx column with NO sign change. `sign(0)==0` in MATLAB, and `:172` tests
%   abs(s(k)+s(k+1))==0, which is ALSO true when both samples are 0 -- so a flat
%   run of exact zeros counts as a crossing everywhere. Require strictly one sign.
s = sign(Dxi);
for p = lo:hi
    w = s(p:p+want);
    if all(w > 0) || all(w < 0)
        return
    end
end
error('gen_stage7:no_flat_run', 'no sign-stable %d-sample run in [%d,%d]', want, lo, hi);
end

function iso = sim_isoline(Dxi, onsets)
%SIM_ISOLINE  T_Detection `:148-193`, transcribed exactly -- INCLUDING the fact
%   that `zerocrossings` is loop-carried and never cleared (B13). Used to SEARCH
%   for a fixture rather than guess one. Assumes the non-gap branch (`:170`), which
%   is what an evenly-spaced R column guarantees.
n   = numel(onsets);
iso = nan(n - 1, 1);
zc  = [];                                  % loop-carried on purpose: this IS B13
for i = 2:n
    a = onsets(i-1); b = onsets(i);
    sgn = sign(Dxi(a:b));
    for k = 1:abs(a - b)
        zc(k) = double(abs(sgn(k) + sgn(k+1)) == 0); %#ok<AGROW>
    end
    zc = find(zc) + a;
    if ~isempty(zc)
        [~, j] = min(abs(zc - b));
        iso(i-1) = zc(j);
    end
end
end

function [o3, o4] = find_mid_nan_onsets(Dxi, rpeaks, fs)
%FIND_MID_NAN_ONSETS  Onsets for beats 3 and 4 that put a NaN at isoPosition(3).
%
%   Three coupled constraints, which is why guessing failed twice:
%     * isoPosition(1) must be VALID -- else this is door 1 (the deletion), not the
%       interpolation;
%     * beat 4's window must contain no sign change  -> find() over the mask is empty;
%     * beat 3 must leave NO STALE TAIL longer than beat 4's window -- because those
%       leftover entries are nonzero and find() reports them anyway.
%   That last one means B13 actively HIDES B19. Simulate the real loop (stale tail
%   included) and search the outcome; it takes under a second.
onsets = rpeaks - round(0.03 * fs);
for o4len = 4:2:80
    for o3 = 3600:10:7000
        o = onsets; o(3) = o3; o(4) = o3 + o4len;
        if o(4) >= o(5) || o(3) <= o(2); continue; end
        iso = sim_isoline(Dxi, o);
        if ~isnan(iso(1)) && ~isnan(iso(2)) && isnan(iso(3))
            o4 = o(4);
            fprintf('     (B19 door 2: onsets %d/%d -> isoPosition(3) = NaN)\n', o3, o4);
            return
        end
    end
end
error('gen_stage7:no_mid_nan', 'no (onset3, onset4) puts a NaN mid-array');
end

function n = count_crossings(Dxi, a, b)
%COUNT_CROSSINGS  How many crossings `:171-178` finds over the window Dx(a:b).
s = sign(Dxi(a:b));
n = sum(abs(s(1:end-1) + s(2:end)) == 0);
end

function x = full_lead(root, lead)
%FULL_LEAD  The bundled record's LEAD, full length (115 s), demo-filtered.
%   B15 needs the full record: a 12 s slice of lead I never reaches `:478`.
L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
x = L.signal(:, lead);
x = ECG_High_Low_Filter(x, 1000, 1, 40);
x = Notch_Filter(x, 1000, 50, 1);
x = Isoline_Correction(x);
end

function [sig, fs] = base_signal(root)
%BASE_SIGNAL  The bundled 12-lead PTB record, lead 1, filtered as the demo does.
persistent cached_sig cached_fs
if isempty(cached_sig)
    L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
    cached_fs  = 1000;
    x = L.signal(1:20000, 1);            % 20 s -- enough for every fixture below
    x = ECG_High_Low_Filter(x, cached_fs, 1, 40);
    x = Notch_Filter(x, cached_fs, 50, 1);
    cached_sig = Isoline_Correction(x);
end
sig = cached_sig; fs = cached_fs;
end

function [sig, fs] = load_record(root, rec)
%LOAD_RECORD  One record from the fetched corpus, resolved through the manifest.
%   The record id is NOT the file stem (`qtdb__sel104` lives in a file named after
%   the WFDB record), so the manifest is the only correct lookup.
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
error('gen_stage7:no_record', 'record %s is not in data/manifest.json', rec);
end
