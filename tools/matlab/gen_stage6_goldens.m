function gen_stage6_goldens()
%GEN_STAGE6_GOLDENS  Goldens for Remove_PQRS, Remove_QRST and Remove_QRS_single.
%
%   WHAT ALREADY EXISTS, AND WHAT DOES NOT.
%   PORTING-PLAN.md said "Stages 6-8 already have their ground truth on disk".
%   For this stage that is two-thirds true, and the missing third is the part
%   that a deadline can take away for good:
%
%     Remove_QRST        COMPLETE. P_Detection.m:98 calls it, and
%                        P_Detection@exit banks -- in one workspace --
%                        `filteredsignal` (its exact input), `FPT`,
%                        `replaced_signal` (output 1) and `ant` (= its `perc`).
%                        1849 leads. E11 holds by construction. Nothing to do.
%
%     Remove_PQRS        HALF. T_Detection@wavelet/@exit bank `intervalSigmoid`
%                        (output 2) and `signal_prefiltered` (the exact input).
%                        But T_Detection.m:65 returns output 1 into `signal` and
%                        :67/:72 OVERWRITE it before any checkpoint fires, so
%                        `replaced_signal` is nowhere on disk. Group A banks it.
%
%     Remove_QRS_single  NOTHING. No caller anywhere in the toolbox => no
%                        checkpoint => not one byte. Its third output,
%                        `intervalNotSigmoid`, has never been observed. This is
%                        Stage 4's Check_R_Peaks_Multi situation exactly.
%                        Group B banks it.
%
%   AND THE BRANCHES NO RECORD REACHES. Measured over 28.5k beat-iterations on
%   all 1849 corpus leads: Remove_PQRS's left-clip fires 0 times, its `S == 0`
%   (80 ms) arm 0 times, Remove_QRS_single's left-clip 0 times, and the B7b throw
%   0 times. A corpus sweep, however large, CANNOT see them -- so Group C builds
%   them by hand, and each one asserts it took the branch it was written for.
%   (PORTING-PLAN E17/E24: "we have goldens for f" and "our goldens exercise f's
%   interesting branch" are different claims.)
%
%   THE RULE (PORTING-PLAN E11): a golden must satisfy y == f(x) for the x it
%   SHIPS. Every case below saves its own input. The existing crash golden
%   B7b_remove_qrs_single_r_zero.npz does NOT -- it ships an identifier and a
%   stack line and no input at all -- so Group D re-banks it properly.
%
%   NO INSTRUMENTATION. Every value the gate needs is a RETURN VALUE, so calling
%   the functions directly beats adding checkpoint sites, which would mean new
%   SHA-256s, a re-run of the three G-instr gates and a re-run of the 9.4 GB deep
%   sweep to obtain values that are already in the files. Stage 5 wrote this down
%   (PORTING-PLAN:517); it applies verbatim.
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. Nothing here can be
%   produced after that date, and two of the three functions have no other source
%   of ground truth in existence.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage6');        % Tier 1 -- committed
outf = fullfile(root, 'build', 'mat', 'stage6_full');   % Tier 2 -- gitignored
if ~exist(out,  'dir'); mkdir(out);  end
if ~exist(outf, 'dir'); mkdir(outf); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'pristine'));
rehash;

gen_matlab_semantics(out);      % E -- six scalars, and the most irreplaceable
gen_synth_branches(root, out);  % C -- the four branches no record reaches
gen_b7b(root, out);             % D -- both doors, WITH their inputs
gen_qrst_units(root, out);      % F -- Tier-1 units + Get_P_Morphology's input
gen_full_sweep(root, outf);     % A + B -- the corpus sweep (the bulk artefact)

fprintf('\nstage6 goldens -> %s\n         (tier 2) -> %s\n', out, outf);
end


%% =============================================== E. MATLAB scalar semantics
function gen_matlab_semantics(out)
%   Remove_QRST.m:49,50,81,82 all wrap min(...) around a median(...) that CAN be
%   NaN: median(diff(FPT(:,6))) is NaN for a <2-beat FPT, and median(X(index,2))
%   is NaN when the all-rejected fallback arm leaves an empty mask.
%
%   MATLAB's min/max OMIT NaN. NumPy's propagate it, and Python's builtin min is
%   order-dependent with NaN (min(nan,5) -> nan, but min(5,nan) -> 5). Six
%   scalars settle the whole degenerate-FPT question, and after 2026-08-03 nobody
%   can produce them.
S = struct();
S.min_nan_first  = min(NaN, 5);
S.min_nan_second = min(5, NaN);
S.max_nan_first  = max(NaN, 5);
S.max_nan_second = max(5, NaN);
S.median_empty   = median([]);
S.std_empty      = std([]);
S.std_scalar     = std(7);
S.round_half     = round(2.5);

save(fullfile(out, 'matlab_semantics.mat'), '-struct', 'S', '-v7');
fprintf('  semantics   min(NaN,5)=%g  min(5,NaN)=%g  median([])=%g  std(7)=%g\n', ...
        S.min_nan_first, S.min_nan_second, S.median_empty, S.std_scalar);
end


%% ======================================== C. the branches no record reaches
function gen_synth_branches(root, out)
%   One .mat per case: signal + fs + FPT + every output. Each prints WHICH branch
%   it took, read back out of intervalSigmoid, so a fixture that silently fails to
%   reach its branch says so at generation time rather than passing forever.
[sig, fs] = tier1_lead(root, 'example10s', 1);   % 10 s, lead I, 1000 Hz
n = numel(sig);

% ---- Remove_PQRS, left-clip (:86-92).
% For i == 1, Remove_L = round(R/3), so R - Remove_L < 1  <=>  R == 0 -- the "not
% detected" sentinel. (R = 1 gives 1 - 0 = 1, which is NOT < 1.) For i > 1 the
% width is round((R_i - R_{i-1})/3), which is NEGATIVE when the R column steps
% backwards and only makes the window WIDER. So beat 1 carrying the sentinel is
% the only door, and a QRS-only table from a lead where nothing was detected has
% it. Give beat 1 a real S peak so this fixture isolates the clip from the 80 ms arm.
F = qrs_fpt([0 1500 2300 3100], fs);
F(1, 7) = 40;
save_synth(out, 'pqrs__left_clip', sig, fs, F);

% ---- Remove_PQRS, the S == 0 arm (:74-75). Remove_R = round(80e-3*fs) instead of
% round(S - R + 50e-3*fs). Column 7 is the S peak; 0 means "not detected".
F = qrs_fpt([700 1500 2300 3100], fs);
F(:, 7) = 0;
save_synth(out, 'pqrs__s_zero', sig, fs, F);

% ---- Remove_QRS_single, left-clip (:91-99) WITHOUT the throw.
% Here Remove_L = FPT(i-1,6) - FPT(i-1,4) for i > 1 -- the previous beat's R minus
% its QRS ONSET. Put the 0 sentinel in column 4 of beat 1 and Remove_L becomes the
% whole of R_1, so any beat 2 with R_2 <= R_1 clips. Beat 2 is not the last row, so
% :99's unguarded FPT(i+1,6) is in range and the function returns -- which is what
% separates this branch from B7b.
F = qrs_fpt([1000 900 2000], fs);
F(1, 4) = 0;
save_synth(out, 'qrs_single__left_clip', sig, fs, F);

% ---- Remove_QRS_single, the S == 0 arm (:78-79): 60 ms, not Remove_PQRS's 80 ms.
F = qrs_fpt([700 1500 2300 3100], fs);
F(:, 7) = 0;
save_synth(out, 'qrs_single__s_zero', sig, fs, F);

% ---- Remove_QRST, the degenerate FPTs. These are the min(NaN, .) probes.
% 1 beat  -> diff is empty -> median([]) is NaN -> min(NaN, 0.5*fs) is 0.5*fs in
%            MATLAB. X is 0x2, the loop breaks on all(~[]) == all([]) == TRUE, the
%            fallback fires, and median(X([],2)) is NaN again. The beat loop
%            (1:numel-1) never runs, so sig_killed == signal and only `perc` moves.
% 2 beats -> X is still 0x2 (X needs RR(1:end-1) AND RR(2:end)).
% 3 beats -> X is 1x2: std of ONE element is 0 in MATLAB (NaN in NumPy), so
%            Thl1 == Thl2 == 0, the mask is false, and the all-rejected arm fires.
save_synth(out, 'qrst__one_beat',   sig, fs, qrs_fpt(1500, fs));
save_synth(out, 'qrst__two_beat',   sig, fs, qrs_fpt([1500 2300], fs));
save_synth(out, 'qrst__three_beat', sig, fs, qrs_fpt([1500 2300 3100], fs));

% ---- Remove_QRST's fallback else-arm (:78). Real data reaches it on 1024 of 1849
% leads, but pin it by name too. A rhythm irregular enough that the 2-iteration
% Poincare filter keeps fewer than a third of the beats.
save_synth(out, 'qrst__fallback_else', sig, fs, ...
           qrs_fpt([600 1400 1700 2500 2800 3600 3900 4700], fs));

% ---- B38: a ROW-vector signal. Both functions accept it (:48/:50 test isvector
% and do not transpose), but write size(replaced_signal,1) as the right-clip
% interval end -- which is 1 for a row. Bank whatever MATLAB actually does.
F = qrs_fpt([700 1500 2300 n-30], fs);
save_synth(out, 'pqrs__row_vector',       sig(:).', fs, F);
save_synth(out, 'qrs_single__row_vector', sig(:).', fs, F);

% ---- B40: Remove_QRST has no isa(signal,'double') guard (both siblings do), and
% P_Detection.m:93-95 can hand it a SINGLE signal.
save_synth(out, 'qrst__single_precision', single(sig), fs, qrs_fpt([700 1500 2300 3100], fs));
end


%% ================================================================ D. B7b
function gen_b7b(root, out)
%   Remove_QRS_single.m:99 reads FPT(i+1,6) with no `i < size(FPT,1)` guard --
%   the guard branch 3 (:117) HAS. It sits inside the left-clip branch, so it
%   throws only when the LAST row clips.
%
%   PARITY.md's E4 correction found one door and stopped: i == 1, where
%   Remove_L = round(R/6) and the door is R == 0. There is a SECOND, wider one.
%   For i > 1, Remove_L = FPT(i-1,6) - FPT(i-1,4), so a 0 in column 4 (QRS onset
%   not detected) plus an R column that steps backwards reaches :99 with NO
%   sentinel in column 6 at all. Both doors are banked; both must throw.
[sig, fs] = tier1_lead(root, 'example10s', 1);

S = struct('fs', fs);
S.signal = sig;

% Door 1 (E4's): a single beat carrying the column-6 sentinel.
F1 = qrs_fpt(0, fs);
S.r_zero__FPT = F1;
S = probe(S, 'r_zero', @() Remove_QRS_single(sig, fs, F1));

% Door 2 (the one E4 misses): no sentinel in column 6 anywhere.
F2 = qrs_fpt([1000 2000 1500], fs);
F2(2, 4) = 0;            % beat 2's QRS onset undetected -> Remove_L = 2000
S.nonmonotone_last__FPT = F2;
S = probe(S, 'nonmonotone_last', @() Remove_QRS_single(sig, fs, F2));

% The negative control. E4's whole point: a REALISTIC single beat does NOT throw,
% and a test written against the register as originally stated would have asserted
% a throw, seen a clean return, and been "fixed" by weakening the test.
F3 = qrs_fpt(457, fs);
S.real_beat__FPT = F3;
S = probe(S, 'real_beat', @() Remove_QRS_single(sig, fs, F3));

save(fullfile(out, 'b7b.mat'), '-struct', 'S', '-v7');
end


%% ==================================================== F. Remove_QRST units
function gen_qrst_units(root, out)
%   Remove_QRST is already gated on 1849 leads for free (P_Detection@exit), so
%   these are a fast committed regression net, not the gate. Lead 4 is aVR -- the
%   polarity split Stage 4 found to be the only place 'peaksQRS' separates.
%
%   Also banks Get_P_Morphology's DIFFERENT input distribution
%   (Get_P_Morphology.m:44-51 -- baseline removal + isoline, NOT the Gaussian
%   band-pass P_Detection uses). Stage 11 needs it and cannot make it then.
records = {'example10s', 'mitdb__106', 'incartdb__I01', ...
           'ptbxl__records500_00000_00001_hr', 'qtdb__sel104'};

for k = 1:numel(records)
    rec = records{k};
    [sig, fs] = load_record(root, rec);

    f = ECG_High_Low_Filter(sig, fs, 1, 40);
    f = Notch_Filter(f, fs, 50, 1);
    f = Isoline_Correction(f);

    leads = [1 min(4, size(f, 2))];
    S = struct('fs', fs, 'record', rec, 'leads', leads);
    for c = leads
        FPT = QRS_Detection(f(:, c), fs);
        [sk, perc] = Remove_QRST(f(:, c), fs, FPT);
        S.(sprintf('signal_%02d', c)) = f(:, c);
        S.(sprintf('FPT_%02d',    c)) = FPT;
        S.(sprintf('sig_killed_%02d', c)) = sk;
        S.(sprintf('perc_%02d',   c)) = perc;
        fprintf('  Remove_QRST %-32s lead %2d  %3d beats  perc = %.17g\n', ...
                rec, c, size(FPT, 1), perc);
    end

    % Get_P_Morphology.m:44-45 -- a different pre-conditioning of the SAME signal.
    gpm = ECG_Baseline_Removal(sig, fs, 0.3, 0.3);
    gpm = Isoline_Correction(gpm);
    S.gpm_signal = gpm(:, leads);

    save(fullfile(out, ['qrst_unit__' rec '.mat']), '-struct', 'S', '-v7');
end
end


%% ======================================= A + B. the Tier-2 corpus sweep
function gen_full_sweep(root, outf)
%   The only bulk artefact this stage must create. Rebuilds T_Detection's exact
%   input (Annotate_ECG_Multi.m:97-117: raw -> HP/LP -> notch -> isoline ->
%   per-lead QRS_Detection -> Sync_Beats) and calls Remove_PQRS and
%   Remove_QRS_single DIRECTLY on it.
%
%   Remove_QRST is deliberately NOT swept -- it is already banked on every one of
%   these leads, in P_Detection@exit, with its input beside it.
%
%   Resumable: one DONE marker per record, like gen_goldens.
recs = jsondecode(fileread(fullfile(root, 'data', 'manifest.json')));
if ~iscell(recs); recs = num2cell(recs); end
fprintf('\n  Tier-2 sweep: %d records\n', numel(recs));

n_nan_insig = 0;
for n = 1:numel(recs)
    rec = recs{n};
    dst = fullfile(outf, [rec.id '.mat']);
    if exist(dst, 'file')
        fprintf('  [%3d/%3d] %-34s skip (done)\n', n, numel(recs), rec.id);
        continue
    end

    t0 = tic;
    L  = load(fullfile(root, rec.mat));
    sig = double(L.signal);
    fs  = double(L.fs);

    f = ECG_High_Low_Filter(sig, fs, 1, 40);
    f = Notch_Filter(f, fs, 50, 1);
    f = Isoline_Correction(f);

    nleads = size(f, 2);
    FPT_Cell = cell(nleads, 1);
    for k = 1:nleads; FPT_Cell{k} = QRS_Detection(f(:, k), fs); end
    [~, FPT_Cell] = Sync_Beats(FPT_Cell, fs);       % Annotate_ECG_Multi.m:117

    S = struct('fs', fs, 'nleads', nleads, 'record', rec.id);
    S.signal = f;                                   % E11: ship the x
    for k = 1:nleads
        FPT = FPT_Cell{k};
        S.(sprintf('FPT_%02d', k)) = FPT;
        if isempty(FPT); continue; end

        [rs, isig] = Remove_PQRS(f(:, k), fs, FPT);
        S.(sprintf('pqrs_replaced_%02d', k)) = rs;
        S.(sprintf('pqrs_isig_%02d',     k)) = isig;

        [rs1, isig1, insig1] = Remove_QRS_single(f(:, k), fs, FPT);
        S.(sprintf('single_replaced_%02d', k)) = rs1;
        S.(sprintf('single_isig_%02d',     k)) = isig1;
        S.(sprintf('single_insig_%02d',    k)) = insig1;

        n_nan_insig = n_nan_insig + sum(isnan(insig1(:, 1)));
    end

    save(dst, '-struct', 'S', '-v7');
    fprintf('  [%3d/%3d] %-34s %2d leads @%4d Hz  %5.1fs\n', ...
            n, numel(recs), rec.id, nleads, fs, toc(t0));
end

% intervalNotSigmoid's NaN rows (:107-108) have never been observed by anything.
% If this is 0, say so out loud -- it means the right-clip arm of the third output
% is pinned by nothing but the synthetic fixtures.
fprintf('\n  intervalNotSigmoid NaN rows across the whole sweep: %d\n', n_nan_insig);
end


%% ============================================================== helpers
function save_synth(out, name, sig, fs, FPT)
%SAVE_SYNTH  Run all three functions on one crafted (signal, FPT) and bank
%   everything -- including the throws. Prints the branch each beat took, decoded
%   from intervalSigmoid, so a fixture that misses its branch is loud.
S = struct('fs', fs, 'name', name);
S.signal = sig;
S.FPT    = FPT;

S = probe(S, 'pqrs',   @() cellout(@Remove_PQRS,       sig, fs, FPT, 2));
S = probe(S, 'qrst',   @() cellout(@Remove_QRST,       sig, fs, FPT, 2));
S = probe(S, 'single', @() cellout(@Remove_QRS_single, sig, fs, FPT, 3));

save(fullfile(out, ['synth__' name '.mat']), '-struct', 'S', '-v7');
fprintf('  synth %-26s %d beats @%4d Hz\n', name, size(FPT, 1), fs);
end


function s = cellout(fn, sig, fs, FPT, nout)
%CELLOUT  Call FN and return its NOUT outputs as a struct, so probe() banks them
%   individually instead of banking only "it returned".
s = struct();
switch nout
    case 2
        [a, b] = fn(sig, fs, FPT);
        s.out1 = a; s.out2 = b;
    case 3
        [a, b, c] = fn(sig, fs, FPT);
        s.out1 = a; s.out2 = b; s.out3 = c;
end
end


function F = qrs_fpt(rpeaks, fs)
%QRS_FPT  A QRS-only FPT (columns 4-8 filled, the rest 0) around given R peaks,
%   shaped exactly like the one QRS_Detection emits.
r = rpeaks(:);
F = zeros(numel(r), 13);
F(:, 4) = max(r - round(0.04 * fs), 1);   % QRS onset
F(:, 5) = max(r - round(0.02 * fs), 1);   % Q
F(:, 6) = r;                              % R
F(:, 7) = r + round(0.02 * fs);           % S
F(:, 8) = r + round(0.04 * fs);           % QRS offset
F(r == 0, 4:8) = 0;                       % the sentinel row stays all-zero
F(r == 0, 6)   = 0;
end


function [sig, fs] = tier1_lead(root, rec, lead)
%TIER1_LEAD  One filtered lead, cut to 5 s.
%
%   The cut is a size decision, not a scientific one: these fixtures carry a signal
%   AND three blanked copies of it each, so 10 s of them blows the committed-golden
%   budget (`make check-size`, 10 MiB) on its own. Blanking is per-beat and local, so
%   5 s exercises every branch 10 s would. NOTE the cut happens BEFORE the filtering,
%   not after -- slicing a filtered signal would ship an x for which y ~= f(x), which
%   is exactly the defect erratum E11 records in the Stage-0 goldens.
[s, fs] = load_record(root, rec);
s = s(1:min(5000, size(s, 1)), :);
f = ECG_High_Low_Filter(s, fs, 1, 40);
f = Notch_Filter(f, fs, 50, 1);
f = Isoline_Correction(f);
sig = f(:, lead);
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


function S = probe(S, name, fn)
%PROBE  Record whatever FN does -- throw or not. Mirrors gen_stage5_goldens.
try
    r = fn();
    S.([name '__threw']) = false;
    if isstruct(r)
        names = fieldnames(r);
        for k = 1:numel(names)
            S.([name '__' names{k}]) = r.(names{k});
        end
    else
        S.([name '__result']) = r;
    end
    fprintf('    %-22s no throw\n', name);
catch ME
    S.([name '__threw']) = true;
    S.([name '__identifier']) = ME.identifier;
    S.([name '__message'])    = ME.message;
    S.([name '__stack_name']) = {ME.stack.name};
    S.([name '__stack_line']) = [ME.stack.line];
    fprintf('    %-22s THROWS %s at %s:%d\n', name, ME.identifier, ...
            ME.stack(1).name, ME.stack(1).line);
end
end
