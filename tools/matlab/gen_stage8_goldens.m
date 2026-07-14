function gen_stage8_goldens()
%GEN_STAGE8_GOLDENS  The P_Detection ground truth the 9.9 GB deep sweep CANNOT hold.
%
%   GROUND-TRUTH INVENTORY (audited per-VARIABLE against the 1849 banked lead-records
%   before a line of this file was written -- PORTING-PLAN E28/E29 exist because "the
%   deep sweep covers it" was false for Stage 6, and E29 because the one checkpoint
%   Stage 6 *did* have was blind to most of its function):
%
%     COMPLETE, free, no MATLAB needed. `P_Detection@exit` was declared with NO
%     varlist, so it snapshots all 78 locals on every one of the 1849 lead-records:
%       signal, samplerate, FPT (in and out), filteredsignal, replaced_signal, ant,
%       Dx, Dx2, sum_sig, swd, swd2, ecg_w, on, off, rpeak, RRint, all_wt_max (per
%       beat), p, p_pos (per block), FPTp, medpr/medpron/medproff.
%     That is the whole forward path, 1849 times over.
%
%     USELESS, and each one changes something:
%       `h`,`sigma`,`length_Gauss`  -- REBOUND THREE TIMES. `:77` builds the HIGH-PASS
%           kernel; `:87` overwrites it with the LOW-PASS one; `:129` overwrites that
%           with the spline bank. @gauss_bp fires at `:90`, AFTER the second bind, and
%           @exit after the third. THE HIGH-PASS KERNEL IS BANKED NOWHERE. It is gated
%           only by composition through `filteredsignal`. Group E buys it.
%       `x`         @exit  -- the CLOBBERED find((on>off)==1) from `:170`, not the
%           wavelet level. (@wavelet.x, which fires at `:149`, is the real one. The
%           two checkpoints are complementary; use each for what it holds.)
%       `FPTp`      @ppos  -- STALE. The checkpoint fires at `:389`; the fill loop is
%           `:393-398`. Banked with 3 columns, never the 4 it ends with. Textbook E28.
%       `p_pos`     @exit  -- the LAST 50-beat block only. Use @template/@ppos.
%       `t`         @exit  -- the last of FOUR rebinds, not the SWT reversal index.
%       `numberofwaves`,`segmint` @p_peaks -- DECLARED AND NEVER BANKED. They are
%           assigned at `:266`/`:270`; the checkpoint fires at `:260`. ECGDELI_CKPT
%           skips a not-yet-existing variable SILENTLY, and audit_goldens.py only ever
%           asserted that a TAG fired, never that a declared VAR landed. Harness gap,
%           not data loss (both are in @exit) -- but it has been invisible all project.
%
%   AND THE HOLE THE AUDIT WAS FOR:
%
%     `take_wt_max == 0` -- THE ENTIRE `else` HALF OF search_p (`:438-474`): ~35 lines,
%     six sub-branches, ZERO coverage. gen_goldens.m:144 calls P_Detection with THREE
%     arguments, so take_wt_max is 1 on all 4112+ banked search_p hits. It is a
%     DOCUMENTED PUBLIC OPTION (varargin{1}, and the file's own Example Usage line 40
%     passes it) with not one byte of ground truth. This is Stage 8's E28.
%
%     And buying it over corpus records is NOT enough. Measured on 3230 beats: the
%     four CLIP sub-branches get 0 hits even with take_wt_max=0, because wt_max(1) is
%     never within p_width = round(fs/40) of either end of a real recording. They need
%     SYNTHETIC signals. Group A2/A3 searches for them rather than guessing -- three
%     hand-picked configurations missed, exactly as Stage 7's B19 windows did.
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. After that nothing here can
%   be re-run and any branch still lacking a fixture loses its ground truth for good.
%
%   THE RULE (PORTING-PLAN E11): a golden must satisfy y == f(x) for the x it SHIPS.
%   Every fixture below saves its own input.
%
%   THE PROOF: every fixture runs on the INSTRUMENTED tree and banks the checkpoint
%   variable that CANNOT EXIST unless it reached its branch. A fixture that does not
%   assert it took the branch it was written for is decoration -- Stage 4 shipped two
%   that never reached their crash path, and nobody noticed for a stage and a half.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage8');        % Tier 1 -- committed
outf = fullfile(root, 'build', 'mat', 'stage8_full');   % Tier 2 -- gitignored
if ~exist(out,  'dir'); mkdir(out);  end
if ~exist(outf, 'dir'); mkdir(outf); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'instr'));
addpath(fullfile(root, 'build', 'matlab', 'rig'));
rehash;

fprintf('gen_stage8_goldens: P_Detection -- the branches no record reaches\n');

% THE SHARED x. Every synth__/seg__/crash__ fixture below is driven by the SAME base
% signal -- only the FPT differs, which is the entire point of the unpoliced-column door.
% Banking one copy and having the fixtures NAME it keeps the committed tree honest: 13
% byte-identical copies of a 20k-sample array is waste, not fidelity, and it is what put
% the first run of this file 5 MB over `make check-size`. E11 is satisfied either way --
% the x is still committed, exact, and one file away from its y.
[sig0, fs0] = base_signal(root);
Sb = struct('signal', sig0, 'fs', fs0, ...
            'note', 'the shared x for every synth__/seg__/crash__ fixture; see signal_ref');
save(fullfile(out, 'base_signal.mat'), '-struct', 'Sb', '-v7');

gen_matlab_semantics(out);         % G -- scalar semantics; the most irreplaceable
gen_hp_kernel(out);                % E -- the high-pass kernel, banked NOWHERE else
gen_take_wt_max(root, outf);       % A1 * the centrepiece: the whole else-half  [Tier 2]
gen_search_p_clips(root, out);     % A2/A3 -- the clip branches, searched not guessed
gen_segmentation(root, out);       % B -- the two corpus-dead segmentation branches
gen_degenerate_fpt(root, out);     % C -- sp<=1, and B41 through P_Detection's frame
gen_other_doors(root, out);        % D -- mahal, widening, low fs, single, nargin>4
gen_tier1_units(root, out);        % F1 -- committed regression net on real leads
gen_p_endtoend(root, outf);        % F2 -- Annotate_ECG_Multi's DEFAULT flag  [Tier 2]

fprintf('gen_stage8_goldens: done -> %s (Tier 1), %s (Tier 2)\n', out, outf);
end


% =========================================================================
% G -- MATLAB scalar semantics. A dozen lines, and after 2026-08-03 they are
% unobtainable at any price. Every one decides a P_Detection branch.
% =========================================================================
function gen_matlab_semantics(out)
S = struct();

% THE structural fact of this file. `p` is cell(N-1, 3) but the search loop `:182`
% runs to length(off)-1 = N-2, so p{N-1,1} is NEVER ASSIGNED -- and cell2mat SILENTLY
% DROPS the trailing 0x0. `p` therefore has exactly N-2 rows, which is exactly
% size(FPT(2:end-1,:),1). The design is coherent. But a port that transcribes the loop
% as a list.append gets N-1 rows and shifts EVERY downstream index by one, and the
% error surfaces 200 lines later in the template blocks. This probe is the pin.
C = {[1 2 3 4 5]; [6 7 8 9 10]; []};
S.cell2mat_drops_trailing_empty = cell2mat(C);          % 2x5, NOT 3x5
S.cell2mat_rows                 = size(cell2mat(C), 1); % 2

% `:267` numberit=ceil(length(p)/50) -- `length` of a MATRIX is max(size), not rows.
% With fewer than 7 beats `p` is (N-2)x5 and length(p) is 5, not N-2. Benign here
% (ceil(5/50)==ceil(k/50)==1 for k<=50) but it is NOT a 1:1 transliteration, and a
% port that writes p.shape[0] is right for the wrong reason. Pin the semantics.
S.length_matrix_4x5 = length(zeros(4, 5));   % 5
S.length_matrix_1x5 = length(zeros(1, 5));   % 5
S.length_matrix_99x5 = length(zeros(99, 5)); % 99

% The `:404-407` cascade when FPTp is all-zero (which is what `:285`'s sp<=1 skip
% leaves behind -- Group C). median of an empty selection is NaN, silently; round(NaN)
% is NaN; and `NaN < 0` is FALSE, so `:407`'s guard takes the ELSE arm and writes NaN
% into FPT(1,1:3). Not a throw. Worse than a throw.
S.median_empty_col   = median(zeros(0, 1));      % NaN
S.round_nan          = round(NaN);               % NaN
S.nan_lt_zero        = double(NaN < 0);          % 0 -> the ELSE arm runs
S.median_nan_propagates = median([NaN 1 2]);     % NaN -- median does NOT omit
S.empty_range_2_1    = 2:1:1;                    % 1x0

% `:76`/`:86`/`:162`/`:173`/`:270`/`:429` -- round is ties-AWAY-FROM-ZERO, ~16 sites.
S.round_half_away    = [round(2.5) round(-2.5) round(0.5) round(1.5)];
% `:173`'s step. At fs<50 this is ZERO and `while on>=off; off=off+0; end` HANGS.
S.round_10ms_fs20    = round(10 * 10^(-3) * 20);   % 0  <- the infinite loop
S.round_10ms_fs40    = round(10 * 10^(-3) * 40);   % 0  <- still zero
S.round_10ms_fs50    = round(10 * 10^(-3) * 50);   % 1  <- the first safe rate
S.round_10ms_fs250   = round(10 * 10^(-3) * 250);  % 3

% `:203` sortrows(A,[-6 -1]): descending on |amp|, ties broken by DESCENDING position.
% A tie is not exotic -- two extrema of a quantised signal share an amplitude often.
A = [10 0.5 1 0 0 0.5; 20 -0.5 -1 0 0 0.5; 30 0.25 1 0 0 0.25];
S.sortrows_desc_tie = sortrows(A, [-6 -1]);      % rows 2,1,3 -- position 20 BEFORE 10

% `:351`/`:368` dsearchn: nearest point, and the tie rule decides B45's arm.
S.dsearchn_exact      = dsearchn([1;5;9], 5);
S.dsearchn_tie        = dsearchn([1;5], 3);       % equidistant -> which index?
S.dsearchn_below      = dsearchn([3;7], 1);
S.dsearchn_above      = dsearchn([3;7], 99);

% `:294`/`:296`/`:299` and search_p `:450` -- the two identifiers this file can throw.
try; a = zeros(1, 77); a(1, :) = zeros(1, 76);
catch ME; S.subsassign_id = ME.identifier; S.subsassign_msg = ME.message; end
try; v = (1:10)'; v(0:5); %#ok<VUNUS>
catch ME; S.zero_index_id = ME.identifier; S.zero_index_msg = ME.message; end
try; v = (1:10)'; v(-1); %#ok<VUNUS>
catch ME; S.neg_index_id = ME.identifier; S.neg_index_msg = ME.message; end

% `:308` meansegments_pos = mean(segments_fil). MATLAB's mean() reduces along the FIRST
% NON-SINGLETON dimension -- so a (k>1) x 301 matrix gives a 1x301 row, but a 1 x 301
% matrix gives a SCALAR. segments_fil is segments_pos(acc,:), and `acc` is the PCA/Mahal
% outlier mask: when it keeps exactly ONE segment, meansegments_pos collapses to a scalar
% and `:328`'s meansegments_pos(1, 1:segmint-1) throws. That is a live, unregistered crash
% and it is what the flat-lead fixture actually hits -- NOT mahal, which does not throw at
% all (see below). A port using np.mean(axis=0) is IMMUNE to it and would silently return
% an FPT where MATLAB dies. This is the probe that pins the shape rule.
S.mean_row_collapses_to_scalar = mean(zeros(1, 301));        % scalar
S.mean_row_size                = size(mean(zeros(1, 301)));  % [1 1]  <- NOT [1 301]
S.mean_matrix_size             = size(mean(zeros(4, 301)));  % [1 301]
S.mean_empty_rows_size         = size(mean(zeros(0, 301)));  % [1 301], all NaN

% `:304`/`:306` on a rank-0 score -- the flat-lead door. compat.mpca_mahal computes
% (s-mean)^2/var(s,ddof=1), which for an all-zero score is 0/0 = a SILENT NaN. If
% MATLAB throws instead, the port has a hole it cannot see. This is the probe that
% tells us which, and it is unbuyable after the deadline.
Z = zeros(8, 20);
try
    [~, sc] = pca(Z, 'NumComponents', 1);
    S.pca_zero_score = sc;
    S.pca_zero_score_ok = true;
catch ME
    S.pca_zero_score_ok = false;
    S.pca_zero_id = ME.identifier; S.pca_zero_msg = ME.message;
end
if isfield(S, 'pca_zero_score')
    try
        S.mahal_zero_var = mahal(S.pca_zero_score, S.pca_zero_score);
        S.mahal_zero_var_ok = true;
        fprintf('  mahal(zero-variance score) RETURNS -- no throw\n');
    catch ME
        S.mahal_zero_var_ok = false;
        S.mahal_zero_id = ME.identifier; S.mahal_zero_msg = ME.message;
        fprintf('  mahal(zero-variance score) THROWS %s\n', ME.identifier);
    end
end

save(fullfile(out, 'matlab_semantics.mat'), '-struct', 'S', '-v7');
fprintf('  matlab_semantics            %d probes\n', numel(fieldnames(S)));
end


% =========================================================================
% E -- The Gaussian band-pass kernels, both of them.
%
% `h` is rebound three times and the binding the port needs -- the identity-minus-
% Gaussian HIGH-PASS at `:77-78` -- survives in NO checkpoint on any of the 1849
% lead-records. Ten lines of MATLAB close it.
%
% Note length_Gauss(LP) = round(8*sigma) is EVEN at fs=257 (22) and fs=500 (42).
% conv(...,'same') with an even kernel is exactly where MATLAB's centre slice and
% NumPy's disagree by one sample -- erratum E8, and compat.mconv_same's whole reason
% to exist. Banking conv() on a fixed reference vector is what pins it.
% =========================================================================
function gen_hp_kernel(out)
S = struct();
ref = sin(2*pi*(0:63)'/17) + 0.3*cos(2*pi*(0:63)'/5);   % a fixed 64-sample reference
S.ref = ref;

rates = [128 200 250 257 360 500 1000];
S.rates = rates;
for k = 1:numel(rates)
    fs = rates(k);
    t = sprintf('fs%d', fs);

    % `:74-78` -- the high-pass. NEGATED fspecial, then the identity spike.
    sigma_hp = fs / (2 * pi * 1);
    lg_hp    = 2 * round(4 * sigma_hp) + 1;             % ODD by construction
    h_hp     = -fspecial('gaussian', [lg_hp, 1], sigma_hp);
    h_hp((lg_hp + 1) / 2) = 1 + h_hp((lg_hp + 1) / 2);

    % `:84-87` -- the low-pass. Plain fspecial, EVEN length at 257 and 500.
    sigma_lp = fs / (2 * pi * 15);
    lg_lp    = round(8 * sigma_lp);
    h_lp     = fspecial('gaussian', [lg_lp, 1], sigma_lp);

    S.(['sigma_hp_' t])  = sigma_hp;
    S.(['lg_hp_' t])     = lg_hp;
    S.(['h_hp_' t])      = h_hp;
    S.(['sigma_lp_' t])  = sigma_lp;
    S.(['lg_lp_' t])     = lg_lp;
    S.(['h_lp_' t])      = h_lp;
    S.(['lg_lp_even_' t]) = double(mod(lg_lp, 2) == 0);

    % The composition, on the shipped reference. This is the only thing that pins
    % mconv_same's offset for an EVEN kernel against real MATLAB.
    S.(['conv_hp_' t]) = conv(ref, h_hp, 'same');
    S.(['conv_lp_' t]) = conv(ref, h_lp, 'same');

    fprintf('  hp_kernel fs=%-5d  HP len %4d (odd)   LP len %3d (%s)\n', ...
            fs, lg_hp, lg_lp, ternary(mod(lg_lp, 2) == 0, 'EVEN <- mconv_same', 'odd'));
end
save(fullfile(out, 'gauss_kernels.mat'), '-struct', 'S', '-v7');
end


% =========================================================================
% A1 -- take_wt_max = 0. THE CENTREPIECE.
%
% The whole `else` half of search_p (`:438-474`) has never been executed by anything
% this project has ever run. Here it is executed on real leads, at seven sample rates,
% on BOTH P polarities -- an inverted-P lead is the only thing that reaches the `min`
% arm at `:457-470`, because sign(wt_max(1,3)) is what selects it.
%
% Each record is run TWICE on byte-identical input, with and without the 4th argument.
% The pair is self-checking: the diff isolates take_wt_max and nothing else. And it is
% the only fixture in which p(1,2) -- the P-peak AMPLITUDE -- is load-bearing, because
% under take_wt_max=1 `:438` writes it and nothing downstream ever reads it. So this is
% also the only fixture that can catch the file's nastiest mis-port trap: search_p's
% parameter is NAMED `filteredsignal`, but both call sites (`:217`, `:239`) pass
% `replaced_signal` -- the QRST-BLANKED signal. A port that reads the name and wires up
% the band-passed signal is wrong, and under take_wt_max=1 it is INVISIBLY wrong.
% =========================================================================
function gen_take_wt_max(root, out)
recs = {'example10s', 'mitdb__106', 'qtdb__sel104', 'incartdb__I01', ...
        'edb__e0103', 'ptbxl__records500_00000_00001_hr', 'ludb__data_18', 'nstdb__118e06'};
for r = 1:numel(recs)
    try
        [raw, fs] = load_record(root, recs{r});
    catch
        fprintf('  twm   %-34s skip (not fetched)\n', recs{r});
        continue
    end
    nlead = size(raw, 2);
    % Lead 1, and aVR (lead 4) where it exists: aVR inverts the P wave, and that is
    % the ONLY lever that flips sign(wt_max(1,3)) to -1 and opens the `min` arm.
    for lead = unique([1 min(4, nlead)])
        x = raw(1:min(round(10 * fs), size(raw, 1)), lead);   % CUT FIRST (E11)
        x = ECG_High_Low_Filter(x, fs, 1, 40);
        x = Isoline_Correction(x);
        FPT = QRS_Detection(x, fs);
        if size(FPT, 1) < 4; continue; end

        S = struct('fs', fs, 'signal', x, 'FPT', FPT, 'record', recs{r}, 'lead', lead);
        S = pprobe(S, 'wtmax1', @() P_Detection(x, fs, FPT));       % the banked default
        S = pprobe(S, 'wtmax0', @() P_Detection(x, fs, FPT, 0));    % NEVER RUN BEFORE

        % The one-bit proof, and the arm census. Without this the fixture is a wish.
        n0 = count_searchp_arms(S, 'wtmax0');
        n1 = count_searchp_arms(S, 'wtmax1');
        S.wtmax0__arms = n0;  S.wtmax1__arms = n1;
        if n0(1) ~= 0
            error('gen_stage8:twm_not_zero', '%s lead %d: take_wt_max is not 0', recs{r}, lead);
        end
        fprintf(['  twm   %-30s lead %2d @%4d Hz  hits %3d  ' ...
                 'max %3d / min %3d / clip %d  (wtmax1: all %3d)\n'], ...
                recs{r}, lead, fs, n0(2), n0(3), n0(4), n0(5), n1(2));

        save(fullfile(out, sprintf('twm__%s__lead%02d.mat', recs{r}, lead)), ...
             '-struct', 'S', '-v7');
    end
end
end


% =========================================================================
% A2/A3 -- the four CLIP sub-branches of search_p. SYNTHETIC, and SEARCHED.
%
% `p_width = round(0.1*samplerate/4)` = round(fs/40) = 25 at 1 kHz. The clip branches
% fire when the winning wavelet extremum lands within p_width of an end of the record.
% Measured over 3230 corpus beats: that NEVER happens, not once, at any rate -- so
% even a take_wt_max=0 corpus sweep leaves these four branches at zero. They are the
% last unlit rooms in the function.
%
%   `:443` wt_max(1) - p_width <  0  -> LEFT clip. And its index reconstruction,
%          `:445` p(1,1) = wt_max(1) - abs(wt_max(1)-p_width) + p(1,1) - 1
%                        = 2*wt_max(1) - p_width + idx - 1,
%          is WRONG (the correct answer is just idx -- the window starts at sample 1),
%          and for a small enough wt_max(1) it goes NON-POSITIVE, so `:454`'s
%          filteredsignal(p(1,1)) THROWS. That is an unregistered live crash.
%   `:443` wt_max(1) - p_width == 0  -> the strict `<0` is FALSE, so it falls to the
%          `else` at `:449`, which slices filteredsignal(0 : 2*p_width) -- index ZERO.
%          A one-sample boundary between "wrong answer" and "crash".
%   `:446` wt_max(1) + p_width > len -> RIGHT clip. Its reconstruction is CORRECT,
%          which makes it a NEGATIVE CONTROL: it proves the clip fired without moving
%          the answer. A port that raises on any clip would pass a crash-only gate.
%
% All of it doubled for the `min` arm (`:459-461`), which sign(wt_max(1,3))==-1 selects.
%
% The geometry is tight enough that guessing does not work (I tried; three hand-picked
% configurations all landed interior). wt_max(1) >= rpeak(1)+1 always, so a LEFT clip
% needs rpeak(1) < p_width -- and the winning extremum inside that sliver. So: a SHORT
% first RR interval places the whole search window inside the clip zone, and a Gaussian
% bump steers which extremum wins. Then SEARCH the grid with a simulator (search_p's
% own inputs are fully determined by :57-203) and only then run the real thing and make
% the checkpoint prove it. This is Stage 7's find_flat_run idiom; it is what the B19
% fixture needed and what Stage 4's B33 fixtures lacked.
% =========================================================================
function gen_search_p_clips(root, out)
% A STRUCTURAL FACT, worth stating before the fixtures: segmint = round(0.15*fs) is
% ALWAYS six times p_width = round(fs/40). So a RIGHT clip -- a P peak within p_width of
% the end -- necessarily puts that same peak within segmint of the end, which necessarily
% takes `:294`'s segmentation branch, which ALWAYS throws (`:296` assigns a short RHS to a
% 2*segmint+1 LHS). The right-clip branch of search_p is reachable; a record that reaches
% it can NEVER produce a finished FPT. The throw IS the golden.
wants = {'left_max', 'left_min', 'left_crash_max', 'left_crash_min', ...
         'boundary', 'right_max', 'right_min'};
for w = 1:numel(wants)
    [sig, FPT, meta] = find_clip_config(wants{w});
    if isempty(sig)
        % LOUD, and NOT papered over. A branch that cannot be opened is a FINDING -- and
        % it has to be said now, while MATLAB still runs, because after 2026-08-03
        % "unreachable" and "we never managed to reach it" become indistinguishable.
        fprintf(['  !! search_p %-16s NO CONFIG FOUND in %d configurations across ' ...
                 '5 rates -- treat as UNREACHABLE and record it\n'], wants{w}, meta.tried);
        continue
    end
    fs = meta.fs;  p_width = meta.p_width;
    S = struct('fs', fs, 'signal', sig, 'FPT', FPT, 'p_width', p_width, ...
               'want', wants{w}, 'predicted_wt_max', meta.wt1, ...
               'predicted_sign', meta.sgn, 'predicted_p11', meta.predicted_p11, ...
               'rpeaks', meta.rpeaks, 'segmint', round(0.1 * fs / 2 * 3), ...
               'note', sprintf('search_p %s: wt_max(1)=%d vs p_width=%d @%d Hz', ...
                               wants{w}, meta.wt1, p_width, fs));
    S = pprobe(S, 'clip', @() P_Detection(sig, fs, FPT, 0));
    S = assert_clip(S, 'clip', wants{w}, meta, p_width);
    save(fullfile(out, sprintf('clip__%s.mat', wants{w})), '-struct', 'S', '-v7');
end
end


function [sig, FPT, meta] = find_clip_config(want)
%FIND_CLIP_CONFIG  Search for a (signal, FPT) that lands search_p in the wanted branch.
%   Predicts with sim_wtmax -- a transcription of `:57-203` -- so the grid is cheap; the
%   real run on the instrumented tree then has to AGREE, or the simulator is wrong and
%   every fixture built on it is suspect. That check has already earned its keep once.
%
%   THREE LEVERS, and the third is the one that matters:
%
%   * rr1 -- a SHORT first RR interval caps every candidate extremum inside the first
%     few samples, because `:184` searches [rpeak(i), rpeak(i+1)] and nothing wider.
%   * fs  -- p_width = round(fs/40), but the wavelet level is x = floor(log2(fs/14)), so
%     sum_sig's oscillation period is ~2^x ~ fs/14. The first extremum therefore cannot
%     appear before ~fs/28 samples, while a CRASH needs wt_max <= p_width/2 = fs/80.
%     fs/28 > fs/80 at EVERY rate -- so scaling fs alone cannot open the crash door, and
%     the search sweeps it only to prove that.
%   * Q(1) -- THE LEVER. Remove_QRST blanks from the Q column rightward, so with the
%     default Q(1) < R(1) the whole head of the record is a sigmoid ramp and every early
%     extremum is an artefact of it. But NOTHING polices column 5. Setting Q(1) LATE (past
%     the bump) leaves the head unblanked, so a bump at sample 6 survives into
%     replaced_signal and puts a genuine sum_sig extremum where no real recording can.
%     This is the same unpoliced-column door Stage 7 used for B13/B19, one column over.
sig = []; FPT = []; meta = struct('tried', 0);
isleft = contains(want, 'left') || strcmp(want, 'boundary');
isneg  = contains(want, 'min');

tried = 0;
for fs = [1000 500 360 250 128]
    p_width = round(0.1 * fs / 4);
    L = 4096;
    if isleft
        r1_grid   = 2:1:max(3, p_width + 2);
        rr1_grid  = [4 6 8 10 12 16 20 30 40 60];
        bump_grid = -20:1:20;
        q1_grid   = [-1 0 1 2 4 8 16 32 64];   % Q(1) RELATIVE to R(1). >0 = LATE = unblanked head.
    else
        r1_grid   = L - 3 * p_width : 1 : L - 6;
        rr1_grid  = [8 12 20 30];
        bump_grid = -3 * p_width : 1 : 0;
        q1_grid   = 0;
    end

    for r1 = r1_grid
        for rr1 = rr1_grid
            for q1 = q1_grid
                for bo = bump_grid
                    tried = tried + 1;
                    [s, F, rp] = build_clip_signal(fs, L, r1, rr1, bo, q1, isneg, isleft);
                    if isempty(s); continue; end
                    try
                        [wt1, sgn, replaced] = sim_wtmax(s, fs, F, ...
                                                         ternary(isleft, 1, numel(rp) - 2));
                    catch
                        continue            % Remove_QRST threw on this FPT: try the next
                    end
                    if wt1 == 0 || sgn ~= ternary(isneg, -1, 1); continue; end

                    % Predict search_p's OWN arithmetic exactly rather than bounding it.
                    % `:444` takes the extremum over replaced_signal(1 : wt_max+p_width),
                    % and `:445` reconstructs the absolute position as
                    % 2*wt_max - p_width + idx - 1 -- where the correct answer is simply
                    % idx, because the window starts at sample 1. Knowing idx is the whole
                    % difference between "this ought to crash" and "this crashes".
                    p11 = NaN;
                    hi = wt1 + p_width;
                    if isleft && hi >= 1 && hi <= numel(replaced)
                        seg = replaced(1:hi);
                        if isneg; [~, idx] = min(seg); else; [~, idx] = max(seg); end
                        p11 = 2 * wt1 - p_width + idx - 1;       % `:445`, verbatim
                    end

                    ok = false;
                    switch want
                        case {'left_max', 'left_min'}
                            ok = (wt1 < p_width) && (p11 >= 1);   % clips, corrupts, survives
                        case {'left_crash_max', 'left_crash_min'}
                            ok = (wt1 < p_width) && (p11 <= 0);   % clips, and `:454` throws
                        case 'boundary'
                            ok = (wt1 == p_width);                % the `<0`-is-false door
                        case {'right_max', 'right_min'}
                            ok = (wt1 + p_width > L) && (wt1 - p_width >= 1);
                    end
                    if ok
                        sig = s; FPT = F;
                        meta = struct('wt1', wt1, 'sgn', sgn, 'r1', r1, 'rr1', rr1, ...
                                      'q1', q1, 'bump', bo, 'rpeaks', rp, ...
                                      'predicted_p11', p11, 'fs', fs, ...
                                      'p_width', p_width, 'tried', tried);
                        fprintf(['     %-16s fs=%4d r1=%4d rr1=%2d q1=%+3d bump=%+3d -> ' ...
                                 'wt_max(1)=%4d (sign %+d)  :445 -> p(1,1)=%g\n'], ...
                                want, fs, r1, rr1, q1, bo, wt1, sgn, p11);
                        return
                    end
                end
            end
        end
    end
end
meta.tried = tried;
end


function [sig, FPT, rp] = build_clip_signal(fs, L, r1, rr1, bump_off, q1_off, isneg, isleft)
%BUILD_CLIP_SIGNAL  Flat baseline + triangular QRS complexes + one steering bump.
%   Remove_QRST needs >= 3 beats (B41) and something QRS-shaped to blank. The bump is the
%   only P-band feature, so it decides which wavelet extremum wins its interval -- but
%   only if the blanking spares it, which is what q1_off is for.
sig = []; FPT = []; rp = [];
if isleft
    rp = [r1, r1 + rr1, round(L * 0.45), round(L * 0.70), L - 200];
else
    % r1 here is rpeak(N-1) -- the RIGHT end. The last SEARCHED interval is
    % [rpeak(N-2), rpeak(N-1)] (the loop stops at length(off)-1), so that is where the
    % bump must go: interval N-1 is never searched at all.
    rp = [200, round(L * 0.30), round(L * 0.55), r1 - 300, r1, min(r1 + rr1, L - 1)];
end
bump_at = r1 + bump_off;
if any(diff(rp) <= 4) || rp(1) < 2 || rp(end) > L - 1; return; end
if bump_at < 2 || bump_at > L - 1; return; end

x = zeros(L, 1);
for k = 1:numel(rp)                          % a triangular QRS: sharp, broadband
    for d = -8:8
        j = rp(k) + d;
        if j >= 1 && j <= L
            x(j) = x(j) + 1.5 * max(0, 1 - abs(d) / 8);
        end
    end
end
% The steering bump: P-wave-shaped (sigma ~ 20 ms), so the 1-15 Hz band-pass keeps it.
sg = 0.02 * fs;
idx = (1:L)';
x = x + ternary(isneg, -1, 1) * 0.9 * exp(-((idx - bump_at).^2) / (2 * sg^2));

FPT = qrs_like(fs, rp);
% Column 5 is UNPOLICED, and Remove_QRST blanks from it rightward. A LATE Q(1) (q1_off>0)
% leaves the head of the record untouched, which is the only way an extremum can survive
% at a sample small enough to clip. Physiologically absurd; perfectly well-typed.
FPT(1, 5) = max(1, rp(1) + q1_off);
sig = x;
end


function [wt1, sgn, replaced] = sim_wtmax(sig, fs, FPT, i)
%SIM_WTMAX  P_Detection `:57-203`, transcribed, for interval I. Returns all_wt_max(1,1:3)
%   and the REPLACED signal -- which is what search_p actually indexes. Its parameter is
%   NAMED `filteredsignal`, but `:217` and `:239` both pass `replaced_signal`. A caller
%   that trusts the name reads the wrong array, and under take_wt_max=1 does so invisibly.
%
%   Including `:121`'s wrong variable (l2 uses length(signal), not length(replaced_signal))
%   -- equal by construction, and replicated so the simulator IS the function.
[sum_sig, replaced, ant, ~] = sim_sumsig(sig, fs, FPT);

rpeak = FPT(:, 6);
RRint = rpeak - circshift(rpeak, 1);  RRint = RRint(2:end);
on  = rpeak(1:end-1) + round(RRint * ant) - round(35 * 10^(-3) * fs);
off = FPT(:, 5) - round(35 * 10^(-3) * fs);  off = off(2:end);
if off(1, 1) <= 0; off(1, 1) = 1; end

d_sum_sig = diff(sum_sig);
di = d_sum_sig(rpeak(i):rpeak(i+1));
t  = 1:length(di) - 1;
pos = find(di(t) >= 0 & di(t+1) < 0);
neg = find(di(t) < 0  & di(t+1) >= 0);
A = [pos; neg];
if isempty(A); wt1 = 0; sgn = 0; return; end
A(:, 3) = -1;
A(1:length(pos), 3) = 1;
A(:, 1) = A(:, 1) + rpeak(i);
A(:, 2) = sum_sig(A(:, 1));
A(:, 4) = on(i);
A(:, 5) = off(i);
A(:, 6) = abs(A(:, 2));
A = sortrows(A, [-6 -1]);
wt1 = A(1, 1);
sgn = A(1, 3);
end


function [sum_sig, replaced_signal, ant, L] = sim_sumsig(sig, fs, FPT)
%SIM_SUMSIG  P_Detection `:57-149`, transcribed exactly.
sig = double(sig(:));

sigma = fs / (2 * pi * 1);                             % :74-78 high-pass
lg = 2 * round(4 * sigma) + 1;
h = -fspecial('gaussian', [lg, 1], sigma);
h((lg + 1) / 2) = 1 + h((lg + 1) / 2);
f = conv(sig, h, 'same');

sigma = fs / (2 * pi * 15);                            % :84-89 low-pass
lg = round(8 * sigma);
h = fspecial('gaussian', [lg, 1], sigma);
f = conv(f, h, 'same');

[replaced_signal, ant] = Remove_QRST(f, fs, FPT);      % :98

x = floor(log2(fs / 2 / 7));                           % :103-107
if x < 1; x = 1; end
L = length(replaced_signal);
if log2(L) == nextpow2(L); l = 2^(nextpow2(L) + 1); else; l = 2^nextpow2(L); end
l1 = floor((l - L) / 2);
l2 = l - length(sig) - l1;                             % :121 -- the WRONG variable
ecg_w = wextend(1, 'sp0', replaced_signal, l1, 'r');
ecg_w = wextend(1, 'sp0', ecg_w, l2, 'l');

g = [0, -2, 2, 0];  h = [1/8, 3/8, 3/8, 1/8];          % :128-129
[~, swd] = swt(ecg_w, x + 1, h, g);
Dx = swd(x, :)';  Dx = Dx((l2+1:end-l1));
t = length(ecg_w):-1:1;
[~, swd2] = swt(ecg_w(t), x + 1, h, g);
Dx2 = swd2(x, :)';  Dx2 = Dx2(t);  Dx2 = Dx2((l2+1:end-l1));
sum_sig = Dx + Dx2;                                    % :149
end


function S = assert_clip(S, name, want, meta, p_width)
%ASSERT_CLIP  Make the CHECKPOINT prove the branch, not the simulator.
%   The simulator chose the configuration; only search_p@exit can testify that MATLAB
%   actually went where we sent it. Stage 4 shipped two crash fixtures that never
%   reached their crash, and the gate stayed green for a stage and a half.
threw = S.([name '__threw']);

% Gather EVERY banked search_p hit and find the one the simulator aimed at -- by VALUE,
% not by index. Hit k is not interval k: `:217` is skipped whenever an interval takes the
% empty-all_wt_max fallback at `:246`, so the two only align when every interval finds a
% peak. Keying on the hit index is how the right-clip fixture first "proved" itself
% against interval 1 and reported a simulator disagreement that was really an off-by-N in
% the assertion. The value is unambiguous; the index is not.
k = 0;  hits = [];
while isfield(S, sprintf('%s__searchp__%03d__wt_max', name, k))
    wt  = S.(sprintf('%s__searchp__%03d__wt_max', name, k));
    twm = S.(sprintf('%s__searchp__%03d__take_wt_max', name, k));
    if twm ~= 0
        error('gen_stage8:twm', '%s: hit %d has take_wt_max = %g, not 0', want, k, twm);
    end
    hits(end+1, 1:2) = [k, wt(1)]; %#ok<AGROW>
    k = k + 1;
end
S.([name '__searchp_hits']) = k;

if contains(want, 'crash') || strcmp(want, 'boundary')
    % The crashing call NEVER banks a hit -- search_p@exit sits at `:475`, the END of the
    % function, and the throw is at `:450`/`:454`/`:460`/`:470`, above it. So the proof is
    % the throw itself: the identifier, and the PRISTINE line inside search_p.
    if ~threw
        error('gen_stage8:no_throw', '%s: expected a throw; it returned', want);
    end
    frames = S.([name '__stack_name']);
    lines  = S.([name '__stack_line_pristine']);
    if ~strcmp(frames{1}, 'search_p')
        error('gen_stage8:wrong_frame', '%s: threw in %s, not search_p', want, frames{1});
    end
    S.([name '__proof_throw_line']) = lines(1);
    fprintf('     %-16s THROWS %s in search_p (pristine :%d)  [predicted wt_max(1)=%d]\n', ...
            want, S.([name '__identifier']), lines(1), meta.wt1);
    return
end

% A RIGHT clip is a P peak within p_width of the end. segmint = round(0.15*fs) is SIX
% TIMES p_width = round(fs/40) at every rate, so that same peak is necessarily within
% segmint of the end too -- which necessarily takes `:294`'s branch, which ALWAYS throws.
% So search_p's right-clip arm is reachable and a record that reaches it can never finish.
% The banked search_p hit proves the arm ran; the throw is the rest of the golden. (A
% fixture that demanded "no throw" here would have been retuned forever: the two branches
% are not independent, and no signal can separate them.)
if threw && ~contains(want, 'right')
    error('gen_stage8:threw', '%s: expected a value, got %s', want, S.([name '__identifier']));
end
if k == 0
    error('gen_stage8:no_searchp', '%s: search_p never ran', want);
end
j = find(hits(:, 2) == meta.wt1, 1, 'first');
if isempty(j)
    error('gen_stage8:sim_disagrees', ...
          ['%s: simulator predicted wt_max(1)=%d, but NO banked search_p hit holds it ' ...
           '(banked: %s). The simulator is WRONG and every fixture built on it is suspect.'], ...
          want, meta.wt1, mat2str(hits(:, 2)'));
end
wt1 = hits(j, 2);
pp  = S.(sprintf('%s__searchp__%03d__p', name, hits(j, 1)));
S.([name '__proof_hit'])    = hits(j, 1);
S.([name '__proof_wt_max']) = wt1;
S.([name '__proof_p'])      = pp;

clipped = (wt1 - p_width < 0) || (wt1 + p_width > numel(S.signal));
if ~clipped
    error('gen_stage8:not_clipped', '%s: wt_max(1)=%d is INTERIOR (p_width=%d)', ...
          want, wt1, p_width);
end
% The correct answer -- what the window's argmax/argmin actually is -- versus what `:445`
% reconstructs. On the LEFT the window starts at sample 1, so the true position IS the
% index; `:445` instead computes 2*wt_max - p_width + idx - 1 and lands elsewhere. On the
% RIGHT the reconstruction is right, so the two agree. That difference is the fixture.
S.([name '__proof_clip_side']) = ternary(wt1 - p_width < 0, 'left', 'right');
if threw
    S.([name '__died_later_at']) = S.([name '__stack_line_pristine'])(1);
    fprintf(['     %-16s hit %d  wt_max(1)=%4d -> p(1,1)=%4d  [%s CLIP REACHED]  ' ...
             'then THROWS %s at :%d  <- segmint(%d) > p_width(%d): a right clip ALWAYS dies\n'], ...
            want, hits(j, 1), wt1, pp(1), upper(S.([name '__proof_clip_side'])), ...
            S.([name '__identifier']), S.([name '__died_later_at']), ...
            round(0.1 * numel(S.signal) * 0 + 0.15 * S.fs), p_width);
else
    fprintf('     %-16s ok  hit %d  wt_max(1)=%4d -> p(1,1)=%4d  [%s CLIP REACHED]\n', ...
            want, hits(j, 1), wt1, pp(1), upper(S.([name '__proof_clip_side'])));
end
end


% =========================================================================
% B -- the two segmentation branches, both dead on all 1849 corpus lead-records.
%
%   `:290` p_pos(i,1)-segmint <= 0   -- the LEFT-pad branch. Live, no throw.
%   `:294` p(i,1)+segmint > len      -- the RIGHT branch, and it ALWAYS THROWS when
%          taken in block 1: `:296` assigns sum_sig(p_pos-segmint : end), which is
%          strictly SHORTER than segments_pos(i,:)'s 2*segmint+1 columns whenever the
%          condition holds. `:297`'s sum_sig(d) is dead code behind it.
%
%   And B18: `:294`'s CONDITION reads the global `p`, while its BODY reads the
%   block-local `p_pos`. In block a>1 the global p(i,1) is an EARLY beat, so the
%   condition is false where it should be true -- and control falls to `:299`'s else,
%   which then throws MATLAB:badsubscript instead of :296's subsassigndimmismatch.
%   B18 CANNOT CHANGE A NUMBER. Its only reachable effect is the name of the exception.
%   That is a much sharper claim than the register's, and B3 is the only fixture that
%   can make it. Buy it.
% =========================================================================
function gen_segmentation(root, out)
[sig, fs] = base_signal(root);
segmint = round(0.1 * fs / 2 * 3);          % 150 at 1 kHz
L = numel(sig);
fprintf('  segmentation: fs=%d segmint=%d L=%d\n', fs, segmint, L);

n = 4096;
x = sig(1:n);

% B1 -- the LEFT pad. `:290` needs the FIRST P peak within segmint of the start. But the
% P peak of interval i belongs to BEAT i+1, and it is the winning wavelet extremum
% anywhere in [rpeak(i), rpeak(i+1)] -- so it is not where the R peaks are, it is where
% the WAVELET says it is. Guessing an FPT and hoping put 3 beats in the interior and 0 in
% the branch on the first try. Search it: under take_wt_max=1, p_pos(i,1) IS wt_max(1),
% so sim_wtmax predicts the very quantity the branch tests.
[FPT, wt1] = find_seg_config(x, fs, n, segmint, 'leftpad');
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', n, 'FPT', FPT, ...
           'segmint', segmint, 'predicted_ppeak', wt1, ...
           'note', ':290 left-pad branch: p_pos(1,1)-segmint <= 0');
S = pprobe(S, 'leftpad', @() P_Detection(x, fs, FPT));
S = assert_segmentation(S, 'leftpad', segmint, n);
save(fullfile(out, 'seg__leftpad.mat'), '-struct', 'S', '-v7');

% B2 -- the RIGHT branch in block 1 (numberit == 1, so p == p_pos and B18 is SILENT --
% that is what makes it the control for B3). It always throws: `:296` assigns
% sum_sig(p_pos-segmint : end), which is strictly shorter than segments_pos(i,:)'s
% 2*segmint+1 columns whenever the branch condition holds. `:297` is dead behind it.
[FPT, wt1] = find_seg_config(x, fs, n, segmint, 'rightpad');
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', n, 'FPT', FPT, ...
           'segmint', segmint, 'predicted_ppeak', wt1, ...
           'note', ':294/:296 right branch, block 1: ALWAYS subsassigndimmismatch');
S = pprobe(S, 'rightpad', @() P_Detection(x, fs, FPT));
if S.rightpad__threw
    fprintf('     rightpad         THROWS %s (pristine :%d)  [p_peak=%d, L=%d, segmint=%d]\n', ...
            S.rightpad__identifier, S.rightpad__stack_line_pristine(1), wt1, n, segmint);
else
    error('gen_stage8:rightpad', ':294 was taken and did NOT throw -- re-read :296');
end
save(fullfile(out, 'seg__rightpad_block1.mat'), '-struct', 'S', '-v7');

% B3 * -- THE HIGHEST-VALUE FIXTURE IN THIS GROUP. The same door with numberit > 1, which
% is the only way in existence to separate B18's two arms.
%
% In block a>1 the global p(i,1) that `:294` reads is an EARLY beat (row i of the whole
% record, not row i of this block), so the condition is FALSE where it should be TRUE, and
% control falls through to `:299`'s else -- which indexes sum_sig past its end and throws
% MATLAB:badsubscript. Fix B18 and the condition is TRUE, `:296` runs, and it throws
% MATLAB:subsassigndimmismatch instead. Same beat, same signal, DIFFERENT EXCEPTION and
% never a different number. B18 cannot corrupt an FPT; it can only mislabel the crash.
% That is a far sharper claim than the register's "wrong beat for every block after the
% first", and this fixture is the only thing that can make it.
n2 = 20000;
x2 = sig(1:n2);
[FPT, wt1] = find_seg_config(x2, fs, n2, segmint, 'b18');
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', n2, 'FPT', FPT, 'segmint', segmint, ...
           'nbeats', size(FPT, 1), 'predicted_ppeak', wt1, ...
           'note', 'B18: numberit>1 -> :294 reads the WRONG (early) beat -> badsubscript, not dimmismatch');
S = pprobe(S, 'b18', @() P_Detection(x2, fs, FPT));
S.b18__numberit = ceil(max(size(FPT, 1) - 2, 0) / 50);
if S.b18__threw
    fprintf(['     b18 numberit=%d  THROWS %s (pristine :%d)  <- B18 changes the ' ...
             'EXCEPTION, never a number\n'], S.b18__numberit, S.b18__identifier, ...
            S.b18__stack_line_pristine(1));
else
    error('gen_stage8:b18', 'the B18 fixture did not throw -- the last P peak is not near the end');
end
save(fullfile(out, 'seg__b18_numberit2.mat'), '-struct', 'S', '-v7');
end


function [FPT, wt1] = find_seg_config(sig, fs, L, segmint, want)
%FIND_SEG_CONFIG  Search for an FPT whose P peak lands in the wanted segmentation branch.
%   Under take_wt_max=1 (the default, and what these fixtures use) search_p returns
%   p(1,1) = wt_max(1) verbatim (`:437`), so p_pos(i,1) IS the winning wavelet extremum
%   and sim_wtmax predicts exactly the quantity `:290`/`:294` test. Search, do not guess:
%   the first hand-picked FPT for :290 put three beats in the interior and none in the
%   branch, which is Stage 4's B33 in miniature.
FPT = []; wt1 = NaN;
switch want
    case 'leftpad'
        for r1 = 10:5:80
            for rr1 = 40:10:200
                rp = [r1, r1 + rr1, round(L * 0.45), round(L * 0.70), L - 200];
                if any(diff(rp) <= 4); continue; end
                F = qrs_like(fs, rp);
                try; w = sim_wtmax(sig, fs, F, 1); catch; continue; end
                if w > 0 && w - segmint <= 0
                    FPT = F; wt1 = w;
                    fprintf('     leftpad          r1=%d rr1=%d -> p_peak=%d <= segmint=%d\n', ...
                            r1, rr1, w, segmint);
                    return
                end
            end
        end
    case 'rightpad'
        for rN1 = L - 20 : -5 : L - segmint
            for rr = [10 20 40]
                rp = [300, round(L * 0.30), round(L * 0.55), rN1 - 400, rN1, min(rN1 + rr, L - 1)];
                if any(diff(rp) <= 4) || rp(end) > L - 1; continue; end
                F = qrs_like(fs, rp);
                try; w = sim_wtmax(sig, fs, F, numel(rp) - 2); catch; continue; end
                if w > 0 && w + segmint > L
                    FPT = F; wt1 = w;
                    fprintf('     rightpad         rN-1=%d -> p_peak=%d, +segmint=%d > L=%d\n', ...
                            rN1, w, w + segmint, L);
                    return
                end
            end
        end
    case 'b18'
        % numberit must be 2 AND the second block must hold at least TWO beats, or
        % `:285`'s `sp>1` skips it and `:294` never runs at all. p has nb-2 rows, so the
        % last block holds mod(nb-2, 50) of them (50 when it divides evenly).
        %
        % The first search returned nb=53 -- 51 rows, last block sp=1 -- and the fixture
        % silently did not throw. That is not a miss, it is the OTHER defect: nb=53 is
        % precisely fixture C2 (a template block of one beat, skipped, its P wave left at
        % zero to poison the medians). Two bugs, one FPT, and only the block census tells
        % them apart. Require sp>=2 here and let C2 own the sp==1 door.
        for rN1 = L - 20 : -5 : L - segmint
            for nb = [54 55 56 60 70 80]
                sp_last = mod(nb - 2, 50);
                if sp_last < 2 || nb - 2 <= 50; continue; end
                rp = [round(linspace(400, rN1 - 600, nb - 2)), rN1, min(rN1 + 20, L - 1)];
                if any(diff(rp) <= 4) || rp(end) > L - 1; continue; end
                F = qrs_like(fs, rp);
                try; w = sim_wtmax(sig, fs, F, numel(rp) - 2); catch; continue; end
                if w > 0 && w + segmint > L
                    FPT = F; wt1 = w;
                    fprintf(['     b18              nbeats=%d (p rows=%d, last block sp=%d) ' ...
                             'rN-1=%d -> p_peak=%d, +segmint=%d > L=%d\n'], ...
                            nb, nb - 2, sp_last, rN1, w, w + segmint, L);
                    return
                end
            end
        end
end
error('gen_stage8:no_seg_config', 'no FPT reaches the %s branch -- widen the search', want);
end


function S = assert_segmentation(S, name, segmint, L)
%ASSERT_SEGMENTATION  Prove from @template which segmentation arm each beat took.
f = [name '__template__p_pos'];
if ~isfield(S, f)
    f = [name '__template__000__p_pos'];
end
if ~isfield(S, f)
    fprintf('     %-16s NO @template -- the block was SKIPPED (sp<=1?)\n', name);
    return
end
pp = S.(f);
left  = sum(pp(:, 1) - segmint <= 0);
right = sum(pp(:, 1) + segmint > L);
S.([name '__n_leftpad'])  = left;
S.([name '__n_rightpad']) = right;
fprintf('     %-16s beats: %d left-pad, %d right-pad, %d interior\n', ...
        name, left, right, size(pp, 1) - left - right);
if strcmp(name, 'leftpad') && left == 0
    error('gen_stage8:no_leftpad', 'the left-pad fixture did not reach :290');
end
end


% =========================================================================
% C -- degenerate FPTs.
%
%   sp <= 1  (`:285`): a template block holding exactly ONE beat is SILENTLY SKIPPED.
%     Its beat keeps Pon = Poff = 0, and those zeros then poison `:404-406`'s medians
%     (S - 0 is an enormous outlier), which set the FIRST and LAST beats' P waves for
%     the whole record. One skipped block corrupts two beats at the other end of the
%     recording. Corpus: 0 of 1849 -- min sp observed anywhere is 4.
%
%   B41 (`:98`): P_Detection calls Remove_QRST UNGUARDED, and it throws on any FPT with
%     fewer than 3 beats. Stage 6 banked this at Remove_QRST's own frame. Bank it here
%     too, with P_DETECTION's frame and pristine line 98 -- because that is the line a
%     user's traceback will name, and it is the line the port must be able to point at.
% =========================================================================
function gen_degenerate_fpt(root, out)
[sig, fs] = base_signal(root);

% 3 beats -> p is 1x5 -> sp == 1 -> the block is skipped -> FPTp stays all-zero.
% (3 is the minimum that survives Remove_QRST at all: 2 beats is B41.)
% 6 beats -> p is 4x5 -> sp == 4: the corpus minimum, and the NEGATIVE control.
% 53 beats -> numberit == 2 and the last block holds exactly ONE beat: the realistic
%   face of the same defect, where 52 beats are delineated and the 53rd silently is not.
for n = [3 4 6 53]
    rp = round(linspace(600, 18000, n));
    FPT = qrs_like(fs, rp);
    S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, 'nbeats', n, ...
               'note', sprintf('%d beats: does any template block have sp<=1?', n));
    S = pprobe(S, 'run', @() P_Detection(sig, fs, FPT));
    S = assert_sp(S, 'run', n);
    save(fullfile(out, sprintf('synth__nbeats%d.mat', n)), '-struct', 'S', '-v7');
end

% B41, through P_Detection's own frame.
for n = [1 2]
    FPT = qrs_like(fs, 2000 * (1:n));
    S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, 'nbeats', n, ...
               'note', 'B41: :98 calls Remove_QRST unguarded; <3 beats -> badsubscript');
    S = pprobe(S, 'b41', @() P_Detection(sig, fs, FPT));
    if ~S.b41__threw
        error('gen_stage8:b41_no_throw', '%d-beat FPT did not throw -- B41 is wrong', n);
    end
    fprintf('     b41 nbeats=%d   THROWS %s in %s (pristine :%d)\n', n, S.b41__identifier, ...
            S.b41__stack_name{1}, S.b41__stack_line_pristine(1));
    save(fullfile(out, sprintf('crash__b41_nbeats%d.mat', n)), '-struct', 'S', '-v7');
end
end


function S = assert_sp(S, name, n)
%ASSERT_SP  Did any template block get sp <= 1? Read it from @template -- or from its
%   ABSENCE, which is the proof: `:285` skips the whole body, so a block with sp<=1
%   fires NO checkpoint at all. The missing file IS the evidence.
k = 0;  sps = [];
while true
    f = sprintf('%s__template__%03d__sp', name, k);
    if isfield(S, f); sps(end+1) = S.(f); k = k + 1; %#ok<AGROW>
    elseif k == 0 && isfield(S, [name '__template__sp'])
        sps = S.([name '__template__sp']); break
    else; break
    end
end
nblocks_expected = max(1, ceil(max(n - 2, 0) / 50));
S.([name '__template_blocks_fired']) = numel(sps);
S.([name '__sp_seen']) = sps;
skipped = nblocks_expected - numel(sps);
S.([name '__blocks_skipped']) = skipped;
fprintf('     nbeats=%-3d  p rows=%-3d  blocks expected %d, fired %d  -> %d SKIPPED (sp<=1)%s\n', ...
        n, max(n - 2, 0), nblocks_expected, numel(sps), skipped, ...
        ternary(skipped > 0, '   <- :285', ''));
end


% =========================================================================
% D -- the doors nothing else opens.
% =========================================================================
function gen_other_doors(root, out)
[sig, fs] = base_signal(root);

% D1 ** -- the DEAD (flat) lead, and it does NOT die where the plan expected.
%
% The hypothesis was pca + mahal on a rank-0 score. MEASURED (matlab_semantics): MATLAB's
% mahal does NOT throw on a zero-variance score -- it returns all-NaN, which is exactly
% what compat.mpca_mahal's (s-mean)^2/var(s,ddof=1) = 0/0 already produces. The feared
% hole is not there, and that is worth knowing: the "obvious" crash was a guess.
%
% What ACTUALLY happens is an empty-template cascade, and it is an unregistered live crash:
%   sum_sig == 0  -> segments_pos == 0 -> tsqreduced == NaN -> acc all false
%   -> segments_fil is 0x301 -> meansegments_pos is 1x301 of NaN
%   -> template_distribution = cumsum(NaN)/sum(NaN) = NaN
%   -> `:311` pon_template  = find(NaN >= 0.05, 1) = EMPTY
%   -> `:316` `if pon_template >= segmint-1` is `if []`, which is FALSE, so it stays EMPTY
%   -> `:327` meansegments_pos(1, []:149) is 1x0, so area_pwavetemp_minus is 1x0
%   -> `:329` area_pwavetemp_minus(END) on an empty cumsum -> MATLAB:badsubscript.
% Four guards in a row (`:316`, `:319`) that cannot fire because `if []` is false.
%
% A flat lead also opens D2 for free: d_sum_sig is all zeros, so `:187` and `:189` both
% find() nothing, all_wt_max is EMPTY, and `:205`/`:247` take the midpoint fallback -- on
% every interval at once, which nothing in the 1849-lead sweep does even once.
flat = zeros(8192, 1);
FPT  = qrs_like(fs, [600 1600 2600 3600 4600 5600 6600]);
S = struct('fs', fs, 'signal', flat, 'FPT', FPT, ...
           'note', ['dead lead: empty all_wt_max (:205) on every interval, then the ' ...
                    'empty-template cascade -> :329 (end) on an empty cumsum. NOT mahal.']);
S = pprobe(S, 'flat', @() P_Detection(flat, fs, FPT));
if S.flat__threw
    fprintf(['     flat lead       THROWS %s (pristine :%d)  <- empty-template cascade, ' ...
             'NOT mahal (which returns NaN)\n'], ...
            S.flat__identifier, S.flat__stack_line_pristine(1));
else
    fprintf('     flat lead       ok -- no throw; the midpoint fallback carried it\n');
end
save(fullfile(out, 'synth__flat_lead.mat'), '-struct', 'S', '-v7');

% D2 -- the surgical version, on a REAL signal: two EQUAL consecutive R peaks make
% `:184`'s slice one sample long, so t = 1:0, both find()s are empty, and exactly ONE
% interval takes the `:205` fallback. Reachable from the public API: Annotate_ECG_Multi
% accepts a caller-supplied FPT, and nothing polices column 6 for duplicates.
FPT = qrs_like(fs, [1000 3000 3000 5000 7000 9000]);
S = struct('fs', fs, 'signal_ref', 'base_signal', 'FPT', FPT, ...
           'note', ':205 empty all_wt_max on ONE interval (equal consecutive R peaks)');
S = pprobe(S, 'equal_r', @() P_Detection(sig, fs, FPT));
save(fullfile(out, 'synth__equal_rpeaks.mat'), '-struct', 'S', '-v7');

% D3 -- off(1) <= 0. Q(2) within 35 ms of the start makes off(1) = Q(2) - 35 negative, and
% `:165-167` clamps it to 1. ONLY off(1) is clamped; off(k>1) and all of `on` are not.
FPT = qrs_like(fs, [1 30 900 1800 2700 3600]);
FPT(2, 5) = 4;
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', 4096, 'FPT', FPT, ...
           'note', ':165-167 off(1)<=0 -> clamped to 1. Only the FIRST element is clamped.');
S = pprobe(S, 'off1', @() P_Detection(sig(1:4096), fs, FPT));
fprintf('     off(1)<=0       off = [%s]\n', ...
        num2str(reshape(getfield_or(S, 'off1__intervals__off', []), 1, [])));
save(fullfile(out, 'synth__off1_clamp.mat'), '-struct', 'S', '-v7');

% D4 -- the `:170-175` widening loop. `x` is the CLOBBERED find((on>off)==1), and it is
% 0x1 -- EMPTY -- on all 1849 corpus lead-records. This is the only time in the project it
% is non-empty.
%
% The first attempt at this fixture used the SAME FPT as D3 and did not open the door, for
% a reason worth writing down: off(1) was clamped to 1, which made off(1) BIGGER, which
% made on(1) > off(1) FALSE. The `:165` clamp actively HIDES the `:170` loop on interval 1.
% So the widening has to be provoked on an interval that is NOT the first -- and the clamp
% is why. Search it: on(i) > off(i) reduces to ant > 1 - Qoff/RR, so a SHORT RR interval
% mid-record is the lever, and `ant` is only knowable by running Remove_QRST.
[FPT, xw] = find_widening_config(sig(1:4096), fs);
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', 4096, 'FPT', FPT, 'predicted_x', xw, ...
           'note', ':170-175 the widening loop -- x non-empty for the first time in the project');
S = pprobe(S, 'widen', @() P_Detection(sig(1:4096), fs, FPT));
xb = getfield_or(S, 'widen__exit__x', []);
if isempty(xb)
    error('gen_stage8:no_widening', 'the widening fixture did not open :170 -- x is still empty');
end
fprintf('     widening loop   x = [%s]  <- NON-EMPTY for the first time in the project\n', ...
        num2str(reshape(xb, 1, [])));
save(fullfile(out, 'synth__widening.mat'), '-struct', 'S', '-v7');

% D5 -- `:104` "Very low sampling frequency" (x < 1 needs fs < 28), plus fs = 40 as the
% control where x == 1 WITHOUT the message.
%   DANGER: at fs < 50, round(10e-3*fs) == 0, so if any on >= off the `:173` loop adds
%   ZERO forever and MATLAB HANGS. Assert on < off before running, or this function
%   never returns. (The port turns that hang into a raise -- the project's only
%   deliberate deviation, because an unbounded loop cannot be golden-tested.)
for fslow = [20 40]
    step = round(1000 / fslow);
    xs = sig(1:step:end);
    n  = min(512, numel(xs));
    xs = xs(1:n);
    rp = round(linspace(60, n - 60, 6));
    FPT = qrs_like(fslow, rp);
    if ~assert_no_widening(xs, fslow, FPT)
        fprintf('     fs=%-3d  SKIPPED: on >= off somewhere and round(10ms*fs)==0 -> MATLAB WOULD HANG\n', fslow);
        continue
    end
    S = struct('fs', fslow, 'signal', xs, 'FPT', FPT, ...
               'note', sprintf(':103 x=floor(log2(%d/2/7)); <1 triggers the low-fs message', fslow));
    S = pprobe(S, 'lowfs', @() P_Detection(xs, fslow, FPT));
    xl = getfield_or(S, 'lowfs__wavelet__x', NaN);
    fprintf('     fs=%-3d  wavelet level x = %g%s\n', fslow, xl, ...
            ternary(fslow < 28, '   <- :104 clamped to 1', ''));
    save(fullfile(out, sprintf('synth__lowfs%d.mat', fslow)), '-struct', 'S', '-v7');
end

% D6 -- a SINGLE-precision signal. `:65-71` casts up, `:93-95` casts back DOWN, and the
% single then flows into Remove_QRST -- which (B40) has no isa(...,'double') cast of its
% own, unlike both its siblings. This is B40's only door, and gen_goldens.m closes it by
% calling double(L.signal), so the deep sweep has flagsingle == 0 on all 1849 leads.
FPT = qrs_like(fs, [600 1600 2600 3600 4600 5600 6600]);
xs = single(sig(1:8192));
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', 8192, 'cast_single', true, 'FPT', FPT, ...
           'note', 'B40: flagsingle=1 -> :93-95 demotes -> Remove_QRST blanks in SINGLE precision');
S = pprobe(S, 'single', @() P_Detection(xs, fs, FPT));
fprintf('     single input    flagsingle = %g\n', getfield_or(S, 'single__gauss_bp__flagsingle', NaN));
save(fullfile(out, 'synth__single.mat'), '-struct', 'S', '-v7');

% D7 -- nargin > 4. `:52-55` disp()s and RETURNS. But `FPT` is BOTH the third input's
% name and the output's, so the bare `return` hands back the INPUT TABLE UNCHANGED --
% no error, no P wave, no warning a caller can trap. The port must return, not raise.
FPT = qrs_like(fs, [600 1600 2600 3600 4600]);
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', 8192, 'FPT', FPT, ...
           'note', ':52-55 nargin>4 -> bare return -> the INPUT FPT comes back unchanged');
S = pprobe(S, 'toomany', @() P_Detection(sig(1:8192), fs, FPT, 0, 99));
if ~S.toomany__threw
    same = isequal(S.toomany__FPT, FPT);
    S.toomany__returns_input_unchanged = double(same);
    fprintf('     nargin>4        returns input unchanged: %d  (cols 1-3 all zero: %d)\n', ...
            same, all(all(S.toomany__FPT(:, 1:3) == 0)));
end
save(fullfile(out, 'synth__too_many_args.mat'), '-struct', 'S', '-v7');

% D8 -- a ROW-vector signal. T_Detection validates and transposes (`:56-59`);
% P_Detection does NEITHER. size(filteredsignal,2) is then N, so `:79`'s conv loop runs
% once per SAMPLE over 1x1 scalars, and conv(scalar, h, 'same') degenerates to a
% multiply by h's centre tap. Silent garbage, no throw. A hard precondition that the
% function does not state and does not check.
FPT = qrs_like(fs, [600 1600 2600 3600 4600]);
xr = sig(1:2048)';                      % 1 x N
S = struct('fs', fs, 'signal_ref', 'base_signal', 'nsamp', 2048, 'transposed', true, 'FPT', FPT, ...
           'note', 'row vector: P_Detection neither validates nor transposes -- silent garbage');
S = pprobe(S, 'rowvec', @() P_Detection(xr, fs, FPT));
save(fullfile(out, 'synth__row_vector.mat'), '-struct', 'S', '-v7');
end


function [FPT, xw] = find_widening_config(sig, fs)
%FIND_WIDENING_CONFIG  An FPT that makes `:170`'s find((on>off)==1) non-empty.
%
%   on(i) > off(i)  <=>  rpeak(i) + round(RR(i)*ant) > Q(i+1)
%                   <=>  ant > 1 - Qoffset/RR(i)      [with Q(i+1) = rpeak(i+1) - Qoffset]
%   so a SHORT RR interval is the lever -- but `ant` is Remove_QRST's Poincare-derived
%   blanking fraction and is not knowable without running it. Hence a search, not algebra.
%
%   It must NOT be interval 1: `:165`'s clamp raises off(1) to 1 and thereby hides the
%   very condition `:170` is looking for. That is why the obvious fixture failed.
FPT = []; xw = [];
qoff = round(0.02 * fs);
for rr_short = [20 30 40 50 60]
    for base = [900 1200 1500]
        rp = [500, base, base + rr_short, base + 900, base + 1800];
        if any(diff(rp) <= 4) || rp(end) > numel(sig) - 1; continue; end
        F = qrs_like(fs, rp);
        try; [~, ~, ant] = sim_sumsig(sig, fs, F); catch; continue; end
        rpeak = F(:, 6);
        RR = rpeak - circshift(rpeak, 1);  RR = RR(2:end);
        on  = rpeak(1:end-1) + round(RR * ant) - round(35 * 10^(-3) * fs);
        off = F(:, 5) - round(35 * 10^(-3) * fs);  off = off(2:end);
        if off(1, 1) <= 0; off(1, 1) = 1; end
        x = find((on > off) == 1);
        if ~isempty(x)
            FPT = F;  xw = x;
            fprintf(['     widening         RR(2)=%d base=%d ant=%.3f -> on>off on interval(s) ' ...
                     '[%s]  (needs ant > 1 - %d/RR = %.3f)\n'], ...
                    rr_short, base, ant, num2str(x(:)'), qoff, 1 - qoff / rr_short);
            return
        end
    end
end
error('gen_stage8:no_widening_cfg', 'no FPT makes on>off -- ant is too small at every RR tried');
end


function ok = assert_no_widening(sig, fs, FPT)
%ASSERT_NO_WIDENING  At fs < 50 the widening step is round(10e-3*fs) == 0, so `:172`'s
%   `while on >= off` never terminates. Refuse to run such a fixture: a generator that
%   hangs at 3 a.m. is worse than one that skips a case and says so.
ok = true;
if round(10 * 10^(-3) * fs) > 0; return; end
try
    [~, ~, ant] = sim_sumsig(sig, fs, FPT);
catch
    ok = false; return
end
rpeak = FPT(:, 6);
RRint = rpeak - circshift(rpeak, 1);  RRint = RRint(2:end);
on  = rpeak(1:end-1) + round(RRint * ant) - round(35 * 10^(-3) * fs);
off = FPT(:, 5) - round(35 * 10^(-3) * fs);  off = off(2:end);
if off(1, 1) <= 0; off(1, 1) = 1; end
ok = ~any(on >= off);
end


% =========================================================================
% F1 -- Tier-1 committed regression net. Cut to 5 s BEFORE filtering (E11).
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
        if size(FPT, 1) < 4; continue; end
        S = struct('fs', fs, 'signal', x, 'FPT', FPT, 'record', recs{r}, 'lead', lead);
        S = pprobe(S, 'run', @() P_Detection(x, fs, FPT));
        save(fullfile(out, sprintf('t1__%s__lead%02d.mat', recs{r}, lead)), ...
             '-struct', 'S', '-v7');
        fprintf('  tier1 %-24s lead %2d  %d beats @%4d Hz\n', recs{r}, lead, size(FPT,1), fs);
    end
end
end


% =========================================================================
% F2 -- Annotate_ECG_Multi's DEFAULT flag, end to end.
%
% 'all' is what a user gets by calling Annotate_ECG_Multi(signal, fs) -- and until
% Stage 8 lands, the toolbox's default entry point has NEVER been gated end to end by
% this project. The Tier-3 broad sweep ran it, but nothing could check its output,
% because P_Detection did not exist in Python. This is the fixture the port has been
% walking toward since Stage 0.
%
% Four records, not one (erratum E24): on a clean 12-lead every lead sees every beat,
% so a 12-lead record CANNOT see B35's fabricated cross-channel median row. The 2-lead
% records at 250/360 Hz are where the leads actually disagree -- and Sync_Beats now runs
% with columns 1-3 populated, which is what makes B34 live (its round(median(...))
% reductions have no >0 mask, so a lead that found no P contributes its 0 sentinel).
% =========================================================================
function gen_p_endtoend(root, out)
recs  = {'mitdb__106', 'qtdb__sel104', 'incartdb__I01', 'ptbxl__records500_00000_00001_hr'};
flags = {'all', 'PQRST', 'PQRS', 'P', 'PT'};
for r = 1:numel(recs)
    try
        [raw, fs] = load_record(root, recs{r});
    catch
        fprintf('  e2e   %-34s skip (not fetched)\n', recs{r});
        continue
    end
    x = raw(1:min(round(5 * fs), size(raw, 1)), :);       % CUT FIRST (E11), then filter
    x = ECG_High_Low_Filter(x, fs, 1, 40);
    x = Notch_Filter(x, fs, 50, 1);
    x = Isoline_Correction(x);

    S = struct('fs', fs, 'signal', x, 'record', recs{r}, 'flags', {flags});
    for f = 1:numel(flags)
        fl = flags{f};
        try
            [MC, Cell] = Annotate_ECG_Multi(x, fs, fl);
            S.([fl '__threw']) = false;
            S.([fl '__FPT_MultiChannel']) = MC;
            for k = 1:numel(Cell)
                S.([fl sprintf('__FPT_Cell_%02d', k)]) = Cell{k};
            end
            S.([fl '__nleads']) = numel(Cell);
            fprintf('  e2e   %-30s %-6s %2d leads, %3d beats @%4d Hz\n', ...
                    recs{r}, fl, numel(Cell), size(MC, 1), fs);
        catch ME
            S.([fl '__threw']) = true;
            S.([fl '__identifier']) = ME.identifier;
            S.([fl '__message'])    = ME.message;
            fprintf('  e2e   %-30s %-6s THROWS %s\n', recs{r}, fl, ME.identifier);
        end
    end
    save(fullfile(out, sprintf('e2e__%s.mat', recs{r})), '-struct', 'S', '-v7');
end
end


% =========================================================================
% helpers
% =========================================================================
function S = pprobe(S, name, fn)
%PPROBE  Run FN under armed checkpoints and bank the result, the throw, and the PROOF.
%
%   Flushes the checkpoints EVEN WHEN THE CALL THROWS -- a fixture that dies in
%   search_p still banked @wavelet and @intervals, and that is exactly the evidence
%   that separates "reached the branch and then crashed" from "crashed on the way to it".
tmp = tempname;
ECGDELI_CKPT_BEGIN(tmp);
try
    FPT_out = fn();
    S.([name '__threw']) = false;
    S.([name '__FPT'])   = FPT_out;
catch ME
    S.([name '__threw'])      = true;
    S.([name '__identifier']) = ME.identifier;
    S.([name '__message'])    = ME.message;
    S.([name '__stack_name']) = {ME.stack.name};
    S.([name '__stack_line']) = [ME.stack.line];
    % These fixtures run on the INSTRUMENTED tree, so ME.stack.line counts the injected
    % ECGDELI_CKPT lines. PARITY, the register and the port all cite PRISTINE lines.
    % Bank both -- a golden that quietly reports a line number from a tree the port has
    % never seen is the kind of lie that cost this project four stages on B15.
    S.([name '__stack_line_pristine']) = arrayfun( ...
        @(k) to_pristine_line(ME.stack(k).line, ME.stack(k).name), 1:numel(ME.stack));
end
try; ECGDELI_CKPT_FLUSH(); catch; end
S = harvest(S, name, tmp);
if exist(tmp, 'dir'); rmdir(tmp, 's'); end
end


function L = to_pristine_line(L, fname)
%TO_PRISTINE_LINE  Undo the instrumenter's line shift.
%
%   instrument.py only ever INSERTS whole lines (gate G-instr-1 proves it byte-for-byte),
%   so the FORWARD map is exact:
%
%       instr(p) = p + #{after-sites s : s < p} + #{before-sites s : s <= p}
%
%   and this function is its inverse. search_p lives in the SAME FILE as P_Detection, so
%   it takes the same shift -- all nine main-function sites sit above it.
%
%   ERRATUM. gen_stage7_goldens' version of this function computes
%
%       L - sum(sites < L)                                   % WRONG
%
%   which compares a PRISTINE site number against an INSTRUMENTED line number. Those are
%   different coordinate systems, and the formula silently miscounts whenever the throw
%   lands in the window just below a site -- for P_Detection, pristine 324..330, which is
%   exactly where the flat-lead crash lives. It reported :328 for a throw that is really
%   at :329, and :329 is a DIFFERENT LINE with a different meaning. Stage 7 got away with
%   it because none of its four crash lines happened to fall in such a window; it is luck,
%   not correctness. Solve the inverse properly instead.
if ~any(strcmp(fname, {'P_Detection', 'search_p'})); return; end
sites_after  = [90 149 175 210 260 330 389 419 475];
sites_before = 54;                   % checkpoints.toml: `where = "before"`
p = L;
for it = 1:6
    pnew = L - (sum(sites_after < p) + sum(sites_before <= p));
    if pnew == p; break; end
    p = pnew;
end
L = p;
end


function S = harvest(S, name, ckptdir)
%HARVEST  Copy the SMALL checkpoint variables into the fixture.
%
%   Multi-hit tags (@allwtmax fires once per beat, @template/@ppos once per 50-beat
%   block, search_p@exit once per call) are banked with a __%03d hit index, exactly as
%   mat2npz.py expands them. A loader that assumes a plain key works on a 15-beat record
%   and dies on a 2273-beat one; a loader that assumes an indexed key does the reverse.
%   Both shapes are real and both are here.
%
%   Deliberately NOT banked: Dx, Dx2, sum_sig, filteredsignal, replaced_signal, swd,
%   swd2, ecg_w. They are hundreds of KB each and the deep sweep already holds them 1849
%   times over. Tier 1 has a hard size gate; these fixtures exist to prove BRANCHES.
want = {'x', 'l', 'l1', 'l2', 'ant', 'on', 'off', 'rpeak', 'RRint', ...
        'i', 'all_wt_max', 'pos_wt_max', 'neg_wt_max', ...
        'p', 'FPTp', 'numberofwaves', 'segmint', ...
        'a', 'numberit', 'sp', 'p_pos', 'local_FPT', 'meansegments_pos', ...
        'template_distribution', 'pon_template', 'poff_template', ...
        'thresh_plus', 'thresh_minus', 'chkvar', ...
        'wt_max', 'p_width', 'take_wt_max', ...
        'flagsingle', 'sigma', 'length_Gauss', 'medpr', 'medpron', 'medproff'};
tags = {'gauss_bp', 'wavelet', 'intervals', 'allwtmax', 'p_peaks', ...
        'template', 'ppos', 'exit', 'exit_too_many_args'};

for t = 1:numel(tags)
    stem = ['P_Detection__' tags{t}];
    w = want;
    if strcmp(tags{t}, 'allwtmax')
        % @allwtmax fires once per BEAT and its varlist carries `on` and `off` -- the
        % WHOLE vectors, re-banked identically on every beat. They are already in
        % @intervals, once. Dropping the 53 redundant copies is most of the difference
        % between a 176 KB fixture and a 90 KB one, and the committed tree has a hard
        % size gate that this stage very nearly blew.
        w = setdiff(w, {'on', 'off'}, 'stable');
    end
    S = harvest_tag(S, name, ckptdir, stem, tags{t}, w);
end
S = harvest_tag(S, name, ckptdir, 'search_p__exit', 'searchp', want);
end


function S = harvest_tag(S, name, ckptdir, stem, short, want)
%HARVEST_TAG  One tag, single-hit or multi-hit.
%
%   ECGDELI_CKPT_FLUSH writes ONE .mat per tag, always. A SINGLE-hit tag holds its
%   variables verbatim; a MULTI-hit tag holds each variable as a 1xK CELL plus n_hits,
%   and it is mat2npz.py -- not MATLAB -- that later expands those to var__000, var__001.
%   Harvest expands them here so the fixture's keys match the deep sweep's, and so
%   count_searchp_arms can read a per-hit census rather than a cell nobody unpacks.
f = fullfile(ckptdir, [stem '.mat']);
if ~exist(f, 'file'); return; end
C = load(f);

if ~isfield(C, 'n_hits')
    S = copy_wanted(S, C, sprintf('%s__%s', name, short), want);
    % A tag that is multi-hit on a long record is SINGLE-hit on a short one -- @template
    % and @ppos fire once per 50-beat block, search_p once per beat. ECGDELI_CKPT_FLUSH
    % then writes the variables verbatim rather than as 1xK cells, and a reader keyed on
    % __000 sees nothing. That polymorphism is real (example10s has one template block;
    % mitdb__100 has 46) and it is exactly the trap the deep-sweep audit flagged. Alias
    % the single hit to __000 so every consumer can key one way.
    if any(strcmp(short, {'searchp', 'allwtmax', 'template', 'ppos'}))
        S.([name '__' short '__n_hits']) = 1;
        S = copy_wanted(S, C, sprintf('%s__%s__000', name, short), want);
    end
    return
end

nh = double(C.n_hits);
S.([name '__' short '__n_hits']) = nh;
for h = 1:min(nh, 400)          % @allwtmax fires once per BEAT; cap the fixture size
    prefix = sprintf('%s__%s__%03d', name, short, h - 1);
    for w = 1:numel(want)
        if ~isfield(C, want{w}); continue; end
        col = C.(want{w});
        if ~iscell(col) || h > numel(col); continue; end
        v = col{h};
        if isempty(v) || numel(v) > 2000; continue; end
        S.([prefix '__' want{w}]) = v;
    end
end
if nh > 400
    S.([name '__' short '__truncated_at']) = 400;   % say so; never truncate silently
end
end


function S = copy_wanted(S, C, prefix, want)
for w = 1:numel(want)
    if isfield(C, want{w})
        v = C.(want{w});
        if numel(v) > 2000; continue; end       % skip the big signals; see harvest()
        S.([prefix '__' want{w}]) = v;
    end
end
end


function n = count_searchp_arms(S, name)
%COUNT_SEARCHP_ARMS  [take_wt_max, hits, n_max_arm, n_min_arm, n_clipped].
%   Read from the banked search_p@exit hits -- the checkpoint, not the simulator. This
%   is the one-bit proof that Group A actually lit the else-half, per ARM.
n = [NaN 0 0 0 0];
k = 0;
while true
    fw = sprintf('%s__searchp__%03d__wt_max', name, k);
    if ~isfield(S, fw); break; end
    wt = S.(fw);
    tw = S.(sprintf('%s__searchp__%03d__take_wt_max', name, k));
    pw = S.(sprintf('%s__searchp__%03d__p_width', name, k));
    if k == 0; n(1) = tw; end
    n(2) = n(2) + 1;
    if wt(1) ~= 0
        if sign(wt(3)) == 1;  n(3) = n(3) + 1; else; n(4) = n(4) + 1; end
        if wt(1) - pw < 0;    n(5) = n(5) + 1; end
    end
    k = k + 1;
end
end


function FPT = qrs_like(fs, rpeaks)
%QRS_LIKE  A plausible QRS-only FPT (columns 4-8) for the given R peaks.
%   Columns 1-3 and 9-13 stay 0 -- ECGdeli's "not detected" sentinel, which is exactly
%   what P_Detection is handed in the real pipeline. It reads only columns 5 and 6
%   (and column 7 for the edge extrapolation at :404-419).
rpeaks = rpeaks(:);
n = numel(rpeaks);
FPT = zeros(n, 13);
FPT(:, 4) = max(1, rpeaks - round(0.03 * fs));   % QRS onset
FPT(:, 5) = max(1, rpeaks - round(0.02 * fs));   % Q
FPT(:, 6) = rpeaks;                              % R
FPT(:, 7) = rpeaks + round(0.02 * fs);           % S
FPT(:, 8) = rpeaks + round(0.03 * fs);           % QRS offset
end


function [sig, fs] = base_signal(root)
%BASE_SIGNAL  The bundled 12-lead PTB record, lead 1, filtered as the demo does.
persistent cached_sig cached_fs
if isempty(cached_sig)
    L = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
    cached_fs = 1000;
    x = L.signal(1:20000, 1);            % 20 s -- enough for every fixture here
    x = ECG_High_Low_Filter(x, cached_fs, 1, 40);
    x = Notch_Filter(x, cached_fs, 50, 1);
    cached_sig = Isoline_Correction(x);
end
sig = cached_sig; fs = cached_fs;
end


function [sig, fs] = load_record(root, rec)
%LOAD_RECORD  One record from the fetched corpus, resolved through the manifest.
%   The record id is NOT the file stem, so the manifest is the only correct lookup.
%   (Passing tools/corpus.toml here instead is erratum E20: it made two deadline-bound
%   golden runs unrunnable for two stages while the table called them "outstanding".)
%
%   `example10s` is the 219th record of the deep sweep and is in NO manifest: it is the
%   bundled PTB example, 12 leads at 1 kHz. Same special case as every gen_stage*.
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
error('gen_stage8:no_record', 'record %s is not in data/manifest.json', rec);
end


function v = getfield_or(S, f, dflt)
if isfield(S, f); v = S.(f); else; v = dflt; end
end


function v = ternary(c, a, b)
if c; v = a; else; v = b; end
end
