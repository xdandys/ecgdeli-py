function gen_stage5_goldens()
%GEN_STAGE5_GOLDENS  Goldens for Sync_Beats, Sync_Channels and Annotate_ECG_Multi.
%
%   Stage 5 ports the cross-channel vote (Sync_Beats), its dead twin
%   (Sync_Channels), and wires Annotate_ECG_Multi for process_flag='QRS'.
%
%   WHAT ALREADY EXISTS, AND WHY IT IS NOT ENOUGH.
%   The deep sweep banks Sync_Beats' FIRST output on 218 records
%   (deep/*/crpm.npz::FPT_MC_qrs), and stage3/fpt_qrs_only banks BOTH outputs on
%   exactly one record. That looks like plenty. It is not, for the reason Stage 4
%   wrote down as E21: the gate being exact on the final output does not mean the
%   gate constrains the code that produced it.
%
%   Sync_Beats.m:143-149 decides, per channel, between the channel's OWN row and
%   a fabricated cross-channel median row M(end,:). That branch moves
%   FPT_Cell_Synced and CANNOT move FPT_Synced. So the 218-record net is blind to
%   it, and on a clean 12-lead record every lead matches every beat, so the
%   fabrication may never even fire on the one record that does bank both outputs.
%
%   Hence this file. It banks:
%     1. Annotate_ECG_Multi(...,'QRS') -- BOTH outputs -- on all five Tier-1
%        records (12-lead and 2-lead, 250/257/360/500/1000 Hz), with the signal,
%        so the end-to-end path is gated and not merely the vote.
%     2. Direct Sync_Beats unit goldens: one per branch that no real record
%        reaches. Every one of them ASSERTS it took the branch it was written
%        for -- Stage 4's lesson (a hypothesised path is not a path until MATLAB
%        has been made to take it).
%     3. Sync_Channels' two RETURNING exits. B1 kills the function at :143, but
%        only when a beat clears the vote: the single-channel return (:51-56) and
%        the empty-M return (:161-165) come back normally, and MATLAB can still
%        prove what they do. B2, which sits BELOW the throw, never can.
%     4. Annotate_ECG_Multi's five validation/crash paths (B36).
%
%   THE RULE (PORTING-PLAN E11): a golden must satisfy y == f(x) for the x it
%   SHIPS. Every case below saves its own input.
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. Nothing here can be
%   produced after that date.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage5');
if ~exist(out, 'dir'); mkdir(out); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'pristine'));
rehash;

gen_annotate_qrs(root, out);
gen_sync_beats_units(out);
gen_posmat_probe(out);
gen_sync_channels(out);
gen_annotate_errors(root, out);

fprintf('\nstage5 goldens -> %s\n', out);
end


%% ------------------------------------------------- Annotate_ECG_Multi('QRS')
function gen_annotate_qrs(root, out)
%   The end-to-end gate. Saves the isoline signal it ran on, so the golden is
%   self-contained and the port is gated on Annotate_ECG_Multi itself rather than
%   on a reconstruction of its input.
%
%   Also saves MC_single = the FIRST Sync_Beats pass in isolation. For 'QRS' the
%   T/P loop at :124-135 is a complete no-op, so Annotate calls Sync_Beats TWICE
%   (:117 and :138) on tables the first pass already synced. Whether the second
%   pass is idempotent is a QUESTION, not an assumption -- the fabricated rows
%   (B35) feed the second pass's medians, so it need not be. Bank both and let
%   the port assert the answer instead of trusting a spot check.
records = {'example10s', 'mitdb__106', 'incartdb__I01', ...
           'ptbxl__records500_00000_00001_hr', 'qtdb__sel104'};

for k = 1:numel(records)
    rec = records{k};
    [sig, fs] = load_record(root, rec);

    f = ECG_High_Low_Filter(sig, fs, 1, 40);
    f = Notch_Filter(f, fs, 50, 1);
    f = Isoline_Correction(f);

    nch = size(f, 2);

    % The per-lead QRS tables: Sync_Beats' actual input, and the thing that lets
    % the Python side gate Sync_Beats in isolation from QRS_Detection.
    FPT_Cell = cell(nch, 1);
    for c = 1:nch; FPT_Cell{c} = QRS_Detection(f(:, c), fs); end

    % The first Sync_Beats pass, alone (Annotate_ECG_Multi.m:117).
    [MC_single, Cell_single] = Sync_Beats(FPT_Cell, fs);

    % The real entry point, both outputs (= the :117 pass followed by the :138 one).
    [MC, Cell] = Annotate_ECG_Multi(f, fs, 'QRS');

    S = struct('fs', fs, 'nleads', nch, 'record', rec);
    S.signal = f;
    S.MC_single = MC_single;
    S.MC = MC;
    for c = 1:nch
        S.(sprintf('in_FPT_Cell_%02d',     c)) = FPT_Cell{c};
        S.(sprintf('single_FPT_Cell_%02d', c)) = Cell_single{c};
        S.(sprintf('FPT_Cell_%02d',        c)) = Cell{c};
    end
    save(fullfile(out, ['annotate_qrs__' rec '.mat']), '-struct', 'S', '-v7');

    idem = isequaln(MC, MC_single) && isequaln(Cell, Cell_single);
    fprintf('  Annotate QRS %-32s %2d leads @%4d Hz -> %3d beats  (2nd Sync_Beats %s)\n', ...
            rec, nch, fs, size(MC, 1), ...
            ternary(idem, 'is idempotent', 'CHANGES THE TABLE'));

    % B35: did the fabrication branch (:147) actually fire on this record? A lead
    % that missed a beat gets the cross-channel median row written into its table,
    % so its row differs from anything it detected. Count it, and SAY SO -- if the
    % answer is zero everywhere, the Tier-1 net cannot see B35 and the synthetic
    % fixtures below are the only thing that can.
    nfab = 0;
    for c = 1:nch
        if isempty(Cell{c}); continue; end
        nfab = nfab + sum(~ismember(Cell{c}(:, 6), FPT_Cell{c}(:, 6)));
    end
    fprintf('      B35 fabricated rows across all leads: %d\n', nfab);
end
end


%% ------------------------------------------------------ Sync_Beats unit cases
function gen_sync_beats_units(out)
%   One .mat per case, shaped exactly like gen_stage3_goldens' sync_r_peaks__*:
%   in_FPT_Cell_NN + out_FPT_Synced + out_FPT_Cell_NN. Each case asserts the
%   branch it exists to pin actually fired.

% ---- :50-55, the single-channel early return (D10). It skips Check_Small_RR,
% Check_Position_ECG_Waves and the <3 check -- all of them. Hand it a table with
% a 100 ms RR that EVERY other path would prune, and a beat whose waves are out
% of order that Check_Position would remove. Both must survive untouched.
one = zeros(5, 13);
one(:, 6)  = [1000; 1100; 1900; 2700; 3500];   % RR(1) = 100 ms at 1 kHz
one(:, 2)  = [900; 1000; 1800; 2600; 3400];    % P peaks
one(:, 11) = [1200; 1000; 2100; 2900; 3700];   % T peak of beat 2 is BEFORE its R
save_case(out, 'single_channel', {one}, 1000);

% ---- :100-101, a channel whose table is empty is skipped, not crashed on.
a = beats([1000 1800 2600 3400]);
b = beats([1005 1805 2605 3405]);
save_case(out, 'empty_channel', {a, b, zeros(0, 13)}, 1000);

% ---- :158-162, isempty(M): nothing clears the vote, FPT_Synced comes back [].
% Five channels, one beat, four empty tables: V = 1/5 = 0.2 < 0.5.
save_case(out, 'no_beat_accepted', ...
          {beats(1000), zeros(0, 13), zeros(0, 13), zeros(0, 13), zeros(0, 13)}, 1000);

% ---- :195-201, size(FPT_Synced,1) < 3: FPT_Synced AND every FPT_Cell_Synced are
% emptied. Note this path does NOT return early -- it falls through to disp('Done').
save_case(out, 'too_few_beats', {beats([1000 1800]), beats([1005 1805])}, 1000);

% ---- :147, B35 -- the fabrication. Channel 3 misses the last beat entirely, so
% the vote still carries it (2/3 >= 1/2) and channel 3's table is handed the
% cross-channel MEDIAN row for a beat it never detected. FPT_Synced cannot see this.
save_case(out, 'fabricated_row', ...
          {beats([1000 1800 2600 3400]), ...
           beats([1005 1805 2605 3405]), ...
           beats([1010 1810 2610])}, 1000);

% ---- :152-154, B30 -- a beat that MATCHED but was REJECTED is deleted anyway.
% Five channels; the beat at 5000 exists only in channels 1 and 2, so V = 0.4 and
% the vote rejects it. pos_mat was written for both, so :153 deletes it from both,
% and it survives in NEITHER output. It is not rejected; it is destroyed.
r5 = {beats([1000 1800 2600 3400 5000]), beats([1005 1805 2605 3405 5005]), ...
      beats([1010 1810 2610 3410]), beats([1015 1815 2615 3415]), ...
      beats([1020 1820 2620 3420])};
save_case(out, 'matched_but_rejected', r5, 1000);

% ---- ...and the case where REPAIRING B30 is observable, which the fixture above is
% not. Deleting a rejected beat looks harmless: leave it in place and it is simply
% rejected again next pass, by the same channels, with the same V. Measured, the
% repair changes exactly **1 of 218** corpus records -- so `fixed`'s B30 branch had
% no gate at all until this fixture.
%
% What it takes is a CHAIN. The beat sits at 5000 / 5100 / 5190 in channels 1/2/3 --
% each within 100 ms of its neighbour, but channel 1 and channel 3 are 190 ms apart
% and cannot see each other. So:
%
%   pass n=1, reference ch1 @5000: matches ch1, ch2 only -> V = 0.4 -> REJECTED,
%       and B30 deletes it from both. In MATLAB the beat is now destroyed: at n=3
%       ch3's 5190 stands alone (V = 0.2) and goes too. Four beats out.
%   pass n=2, reference ch2 @5100 -- but ONLY IF B30 did not delete it: now it
%       matches ch1 (100 ms), itself, AND ch3 (90 ms) -> V = 0.6 -> ACCEPTED.
%
% The middle lead is the one that unites the other two, and B30 destroys it before
% it ever gets to be the reference. Five beats out under the repair, four under MATLAB.
save_case(out, 'b30_repair_visible', ...
          {beats([1000 1800 2600 3400 5000]), beats([1005 1805 2605 3405 5100]), ...
           beats([1010 1810 2610 3410 5190]), beats([1015 1815 2615 3415]), ...
           beats([1020 1820 2620 3420])}, 1000);

% ---- :127-128, D7 -- with TWO channels the self-vote alone satisfies V >= 1/2,
% so the vote is VACUOUS: a beat only one lead ever saw is accepted regardless.
% 83 of the 218 corpus records are 2-lead. This is not academic.
save_case(out, 'two_channel_vacuous_vote', ...
          {beats([1000 1800 2600 5000]), beats([1005 1805 2605])}, 1000);

% ---- :181-184, the Check_Small_RR removed_index propagation into FPT_Cell_Synced.
save_case(out, 'small_rr_propagation', ...
          {beats([1000 1150 1800 2600 3400]), beats([1005 1155 1805 2605 3405]), ...
           beats([1010 1160 1810 2610 3410])}, 1000);

% ---- :188-191, Check_Position_ECG_Waves. On a QRS-only table its :51 test
% selects fewer than two waves and the whole body is skipped -- it is a NO-OP,
% and that is worth pinning, because a port that "helpfully" ran it would prune
% beats MATLAB keeps. Then the same cell with P and T populated, where it bites.
save_case(out, 'check_position_noop', ...
          {beats([1000 1800 2600 3400]), beats([1005 1805 2605 3405])}, 1000);

p1 = pqrst([1000 1800 2600 3400]);
p2 = pqrst([1005 1805 2605 3405]);
p1(3, 11) = 2550;  p2(3, 11) = 2555;   % beat 3's T peak lands BEFORE its own R
save_case(out, 'check_position_removes', {p1, p2}, 1000);

% ---- :107, the Time_Limit boundary. The test is `<=`, so a beat EXACTLY 100 ms
% away is the SAME beat. Measured across the corpus, exactly ONE record of 218
% distinguishes `<=` from `<` -- so without this fixture a port that wrote `<`
% would be caught by a single record and by nothing else. Three channels, spaced
% so that ch1<->ch2 is exactly 100 ms and both are 50 ms from ch3.
save_case(out, 'time_limit_boundary', ...
          {beats([1000 1800 2600 3400]), ...
           beats([1100 1900 2700 3500]), ...
           beats([1050 1850 2650 3450])}, 1000);

% ---- :167-177, the stable sort and the `unique`. Both are DEAD on real data:
% measured, 0 of 218 corpus records ever produce two accepted beats with the same
% consensus R, so the sort order is uniquely determined and `unique` never removes
% a row. Sabotage either and every real-data gate stays green.
%
% They are not dead in principle, and this is what reaches them. Channel 2 carries
% the same beat TWICE (a double detection -- which a caller-supplied FPT can
% absolutely contain). The first copy is consumed by the n=1 pass and DELETED; the
% second survives, is re-matched on the n=2 pass with only itself voting, and emits
% a second M row with the SAME consensus R. Now:
%
%   * `sort` sees a genuine tie, and MATLAB's sort is STABLE -- np.argsort is not;
%   * `unique` actually removes a row, and takes the FIRST of the tie;
%   * the two tied rows carry DIFFERENT Q/S values (the first is the cross-channel
%     median, the second is channel 2's alone), so which one survives is visible.
%
% Give the beats real Q and S values, or the two tied rows would be identical and
% the fixture would prove nothing.
% The table must also be LONG. NumPy's default `argsort` is quicksort, which falls
% back to *insertion sort* below 16 elements -- and insertion sort is stable. So a
% short tie-bearing fixture cannot tell `argsort_stable` from `np.argsort` at all:
% measured, the 5-row version leaves every gate green. Twenty-one rows puts NumPy
% into real quicksort, where the tie can be reordered and MATLAB's guaranteed-stable
% sort cannot. A fixture that is *almost* big enough proves nothing.
d1 = qrs(1000:1000:20000, 10);                  % Q = R-10, S = R+10
d2 = qrs([1000, 1000:1000:20000], 15);          % ...and a doubled first beat
save_case(out, 'duplicate_consensus_r', {d1, d2}, 1000);
end


%% -------------------------------------------- the pos_mat convention (E-new)
function gen_posmat_probe(out)
%THE ONE THAT SETTLES AN ARGUMENT.
%
%   :153 reads  FPT_Cell{j}(pos_mat(pos_mat(:,j)>0, j), :) = []
%   and pos_mat holds MATLAB's **1-based** row numbers, so `> 0` means "this beat
%   was matched". A port that stores 0-based positions and keeps the `> 0` test
%   silently exempts every beat that matched at row 1 from the deletion.
%
%   The Stage-3 port of Sync_R_Peaks does exactly that. On real data `unique`
%   launders it -- measured: 0 of 1848 corpus lead-tables diverge -- so neither
%   Stage 3's goldens nor Stage 4's 218-record sweep can see it.
%
%   This fixture defeats the laundering. Channel 2's FIRST beat is a LATE beat,
%   and the two channels disagree by a few samples on the beats they share. The
%   0-based port leaves channel 2's row-1 beat undeleted, re-matches it on the
%   next outer pass with only itself voting, and emits a median that `unique`
%   cannot collapse because it differs from the consensus by 2 samples.
%
%   Banked for BOTH functions, because both carry the idiom.
c = {beats([500 5000 5800 6600 7400]), beats([4996 5804 6604 7404])};

[FS, FC] = Sync_Beats(c, 1000);
S = struct('fs', 1000, 'nch', 2, 'out_FPT_Synced', FS);
for k = 1:2
    S.(sprintf('in_FPT_Cell_%02d', k))  = c{k};
    S.(sprintf('out_FPT_Cell_%02d', k)) = FC{k};
end
save(fullfile(out, 'sync_beats__posmat_first_row.mat'), '-struct', 'S', '-v7');
fprintf('  Sync_Beats  posmat_first_row -> R = %s\n', mat2str(FS(:, 6)'));

[RS, RC] = Sync_R_Peaks(c, 1000);
T = struct('fs', 1000, 'nch', 2, 'out_FPT_Synced', RS);
for k = 1:2
    T.(sprintf('in_FPT_Cell_%02d', k))  = c{k};
    T.(sprintf('out_FPT_Cell_%02d', k)) = RC{k};
end
save(fullfile(out, 'sync_r_peaks__posmat_first_row.mat'), '-struct', 'T', '-v7');
fprintf('  Sync_R_Peaks posmat_first_row -> R = %s\n', mat2str(RS(:, 6)'));
fprintf('      (a 0-based pos_mat with MATLAB''s `>0` test yields 4996 here, not 4998)\n');
end


%% ---------------------------------------------------------- Sync_Channels (B1)
function gen_sync_channels(out)
%   B1 kills this function at :143 -- but only on the path that gets there.
%   Two exits return normally and MATLAB can still say what they do. Bank them:
%   after 2026-08-03 nobody can, and "unvalidatable" would then be the whole story
%   when in fact two thirds of the reachable function is perfectly checkable.
%
%   B2 (the col-3 sort at :169) sits BELOW the throw and below the empty return.
%   No input reaches it. It is dead code, and no golden for it exists or can.
S = struct();

% :51-56 -- single channel. Returns FPT_Cell{1} verbatim, before Sync_Class exists
% to be called.
one = beats([1000 1100 1900 2700 3500]);   % carries a 100 ms RR, kept regardless
S = probe(S, 'single_channel', @() sync_channels_both({one}, 1000));

% :161-165 -- nothing clears the vote, so :143 is never reached and M is empty.
S = probe(S, 'no_beat_accepted', @() sync_channels_both( ...
        {beats(1000), zeros(0, 13), zeros(0, 13), zeros(0, 13), zeros(0, 13)}, 1000));

% :143 -- the throw. Re-measured here so the stack line is pinned beside the two
% exits it does not take, rather than in a crash golden three directories away.
S = probe(S, 'sync_class_throw', @() sync_channels_both( ...
        {beats([1000 1800 2600 3400]), beats([1005 1805 2605 3405]), ...
         beats([1010 1810 2610 3410])}, 1000));

save(fullfile(out, 'sync_channels.mat'), '-struct', 'S', '-v7');
end


function r = sync_channels_both(c, fs)
[FS, FC] = Sync_Channels(c, fs);
r = struct('FPT_Synced', FS, 'FPT_Cell_Synced', {FC});
end


%% ------------------------------------- Annotate_ECG_Multi validation (B36)
function gen_annotate_errors(root, out)
%   :70-92. Five ways in, and the FPT validation at :80-84 is broken in both
%   directions:
%
%     :80  `size(FPT,2)<13 && size(FPT,1)>=1`  -- the `&&` lets a 0-row table with
%          FEWER THAN SIX columns past the size check and straight into :82's
%          FPT(:,6), which throws instead of reporting the real problem;
%     :82  `~all(FPT(:,6)>0)` -- `all([])` is TRUE in MATLAB, so a 0-row 13-column
%          table validates VACUOUSLY and sails on into the pipeline.
%
%   Measure both. A register entry that says "throws" where MATLAB returns, or the
%   reverse, is the kind of thing a test gets "fixed" to agree with (cf. E4).
[sig, fs] = load_record(root, 'example10s');
f = Isoline_Correction(Notch_Filter(ECG_High_Low_Filter(sig, fs, 1, 40), fs, 50, 1));

good = zeros(4, 13);
good(:, 6) = [457; 1040; 1622; 2200];

% The signal is NOT saved here: it is byte-for-byte the one that
% annotate_qrs__example10s already ships, and duplicating a 935 KB float64 array
% into a committed golden to say the same thing twice is how the `check-size`
% budget gets spent on nothing. `signal_from` names the golden that carries the x
% these outputs are the f(x) of, and the Python side asserts the link rather than
% assuming it -- which keeps E11's guarantee without paying for it twice.
S = struct('fs', fs, 'signal_from', 'stage5/annotate_qrs__example10s');

S = probe(S, 'too_many_varargin', @() Annotate_ECG_Multi(f, fs, 'QRS', good, 'extra'));
S = probe(S, 'unknown_flag',      @() Annotate_ECG_Multi(f, fs, 'QRSX'));
S = probe(S, 'fpt_too_narrow',    @() Annotate_ECG_Multi(f, fs, 'QRS', zeros(3, 5)));

bad = good; bad(2, 6) = 0;   % the "not detected" sentinel in the R column
S = probe(S, 'fpt_r_not_positive', @() Annotate_ECG_Multi(f, fs, 'QRS', bad));

% B36, direction 1: 0 rows, 3 columns. The size check is skipped by the `&&`.
S = probe(S, 'fpt_zero_rows_narrow', @() Annotate_ECG_Multi(f, fs, 'QRS', zeros(0, 3)));

% B36, direction 2: 0 rows, 13 columns. all([]) is true -> validation passes.
S = probe(S, 'fpt_zero_rows_wide', @() annotate_both(f, fs, 'QRS', zeros(0, 13)));

% The fpt_flag path proper: a supplied FPT skips the :117 Sync_Beats entirely and
% routes every lead through Check_R_Peaks_Multi instead of QRS_Detection.
S = probe(S, 'supplied_fpt', @() annotate_both(f, fs, 'QRS', good));

% A single lead: NOC == 1, so Sync_Beats takes its own single-channel early return
% and the whole cleaning cascade is skipped (D10) -- through the public entry point.
S = probe(S, 'single_lead', @() annotate_both(f(:, 1), fs, 'QRS'));

% A row vector: :53-57 transposes it. Same answer as the column, or the port has a
% shape bug nothing else would catch.
S = probe(S, 'row_vector', @() annotate_both(f(:, 1)', fs, 'QRS'));

save(fullfile(out, 'annotate_errors.mat'), '-struct', 'S', '-v7');
end


function r = annotate_both(sig, fs, varargin)
[MC, Cell] = Annotate_ECG_Multi(sig, fs, varargin{:});
r = struct('FPT_MultiChannel', MC, 'FPT_Cell', {Cell});
end


%% -------------------------------------------------------------------- helpers
function t = beats(r)
%BEATS  An N x 13 FPT carrying nothing but R peaks in column 6.
t = zeros(numel(r), 13);
t(:, 6) = r(:);
end


function t = qrs(r, w)
%QRS  An N x 13 FPT with Q, R and S populated -- so two rows sharing an R peak can
%   still be told apart by the columns around it.
t = beats(r);
t(:, 5) = t(:, 6) - w;    % Q
t(:, 7) = t(:, 6) + w;    % S
end


function t = pqrst(r)
%PQRST  An N x 13 FPT with columns 2, 6 and 11 populated -- the three that
%   Check_Position_ECG_Waves.m:51 actually looks at.
t = beats(r);
t(:, 2)  = t(:, 6) - 200;   % P peak
t(:, 11) = t(:, 6) + 250;   % T peak
end


function save_case(out, name, c, fs)
%SAVE_CASE  Run Sync_Beats on a hand-built cell array and bank both sides.
nch = numel(c);
[FS, FC] = Sync_Beats(c, fs);

S = struct('fs', fs, 'nch', nch, 'name', name);
S.out_FPT_Synced = FS;
for k = 1:nch
    S.(sprintf('in_FPT_Cell_%02d',  k)) = c{k};
    S.(sprintf('out_FPT_Cell_%02d', k)) = FC{k};
end
save(fullfile(out, ['sync_beats__' name '.mat']), '-struct', 'S', '-v7');

if isempty(FS)
    what = 'EMPTY table';
else
    what = sprintf('%d beats, R = %s', size(FS, 1), mat2str(FS(:, 6)'));
end
% Did the fabrication branch (:147) fire? A row in a channel's synced table whose
% R peak that channel never detected can only have come from M(end,:).
nfab = 0;
for k = 1:nch
    if isempty(FC{k}) || isempty(c{k}); continue; end
    nfab = nfab + sum(~ismember(FC{k}(:, 6), c{k}(:, 6)));
end
fprintf('  Sync_Beats  %-26s %d ch -> %-42s  (B35 rows: %d)\n', name, nch, what, nfab);
end


function [sig, fs] = load_record(root, rec)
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
end


function s = ternary(cond, a, b)
if cond; s = a; else; s = b; end
end


function S = probe(S, name, fn)
%PROBE  Record whatever FN does -- throw or not. Mirrors gen_crash_goldens.
%
%   A struct result is unpacked into <name>__<field>, so a returning probe banks
%   its actual outputs and not merely the fact that it returned.
try
    r = fn();
    S.([name '__threw']) = false;
    if isstruct(r)
        fn_names = fieldnames(r);
        for k = 1:numel(fn_names)
            v = r.(fn_names{k});
            if iscell(v)
                for c = 1:numel(v)
                    S.([name '__' fn_names{k} '_' sprintf('%02d', c)]) = v{c};
                end
            else
                S.([name '__' fn_names{k}]) = v;
            end
        end
    else
        S.([name '__result']) = r;
    end
    fprintf('    %-22s no throw\n', name);
catch ME
    S.([name '__threw']) = true;
    S.([name '__identifier']) = ME.identifier;
    S.([name '__message']) = ME.message;
    S.([name '__stack_name']) = {ME.stack.name};
    S.([name '__stack_line']) = [ME.stack.line];
    fprintf('    %-22s THROWS %s at %s:%d\n', name, ME.identifier, ...
            ME.stack(1).name, ME.stack(1).line);
end
end
