function gen_filter_goldens()
%GEN_FILTER_GOLDENS  Stage-2 goldens. THIS IS STAGE 0'S GATE.
%
%   All six Filtering/ functions, all three branches (Butterworth / Gauss /
%   Smooth), at every sample rate the corpus offers natively, on all 12 leads.
%
%   No instrumentation is needed here: every checkpoint PORTING-PLAN §5 asks of
%   the filtering stage is already a return value. Call the functions, save the
%   outputs. (ECG_High_Filter and ECG_Low_Filter are called separately as well as
%   through the cascade, which is what makes "after HP" a free checkpoint.)
%
%   The INPUT signal is saved alongside every output. The goldens are only
%   meaningful if Python filters the identical samples, and the resampling to
%   250/257/360/500 Hz happens here, in MATLAB -- so it must be pinned, not
%   reproduced.
%
%   Two tiers are written:
%     filtering/     12 leads, 10 s, Tier 2, gitignored
%     filtering_t1/  lead 1 only, 5 s, Tier 1, committed (§6.3: committed
%                    intermediates are single-lead, because it is the 12-lead
%                    arrays that blow the budget)
%
%   BOTH TIERS FILTER THE SIGNAL THEY SHIP. Tier 1 is not a slice of Tier 2 -- it
%   is an independent run on an independently sliced input. See the comment above
%   the Tier-1 block for why the obvious shortcut is wrong.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out   = fullfile(root, 'build', 'mat', 'filtering');
outt1 = fullfile(root, 'build', 'mat', 'filtering_t1');
for d = {out, outt1}
    if ~exist(d{1}, 'dir'); mkdir(d{1}); end
end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'pristine'));
rehash;

L    = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
base = L.signal(1:10000, :);      % 10 s @ 1000 Hz, all 12 leads
FS   = [250, 257, 360, 500, 1000];

for k = 1:numel(FS)
    fs = FS(k);
    if fs == 1000
        x = base;
    else
        x = resample(base, fs, 1000);
    end

    S = struct();
    S.fs = fs;
    S.x  = x;

    % -- Isoline_Correction. No samplerate argument at all. The hand-rolled
    %    right-closed histogram is the whole difficulty (np.histogram is
    %    left-closed), so the frequency and bin matrices are saved too.
    [S.iso, S.iso_offset, S.iso_freq, S.iso_bins] = Isoline_Correction(x);
    [S.iso512, S.iso512_offset] = Isoline_Correction(x, 512);

    % -- The three filter branches.
    for b = {'B', 'G', 'S'}
        br = b{1};
        S.(sprintf('hp_%s', br))    = ECG_High_Filter(x, fs, 0.5, br);
        S.(sprintf('lp_%s', br))    = ECG_Low_Filter(x, fs, 30, br);
        S.(sprintf('hplp_%s', br))  = ECG_High_Low_Filter(x, fs, 0.5, 30, br);
        % The QRS_Detection settings (0.5/30) and the demo's (1/40) exercise
        % different Butterworth designs; pin both.
        S.(sprintf('demo_%s', br))  = ECG_High_Low_Filter(x, fs, 1, 40, br);
    end

    % -- Baseline removal (pchip). Both outputs; the demo computes `baseline`
    %    and then throws the filtered signal away, so both matter.
    [S.baseline_filt, S.baseline] = ECG_Baseline_Removal(x, fs, 1, 0.5);
    [S.baseline_filt_t, S.baseline_t] = ECG_Baseline_Removal(x, fs, 0.75, 0.75);

    % -- Notch (FFT domain, uses fspecial).
    S.notch50 = Notch_Filter(x, fs, 50, 1);
    S.notch60 = Notch_Filter(x, fs, 60, 1);

    % -- The demo chain end-to-end, which is what every later stage consumes.
    chain = ECG_High_Low_Filter(x, fs, 1, 40);
    chain = Notch_Filter(chain, fs, 50, 1);
    [S.chain_iso, S.chain_offset] = Isoline_Correction(chain);

    save(fullfile(out, sprintf('filtering_%dhz.mat', fs)), '-struct', 'S', '-v7');

    % -- Tier 1: lead 1, 5 s. Long enough that the filtfilt edge transients are
    %    actually inside the window -- at 250 Hz a 1 s slice is only 250 samples,
    %    which is thin for the very padlen/padtype behaviour these goldens exist to
    %    pin. The full 12-lead x 5-rate x 3-branch set above is where Stage 2's gate
    %    runs; this is the committed tripwire.
    %
    %    SLICE THE INPUT, THEN FILTER. The first version of this block filtered the
    %    full 10 s x 12-lead signal and *then* cut lead 1 / first 5 s out of both the
    %    input and the output. That is only valid for a pointwise operation, and none
    %    of these six are: Isoline_Correction subtracts the mode of a histogram taken
    %    over the WHOLE signal. So the committed goldens satisfied y = f(x_full) while
    %    shipping x_5s, i.e. y ~= f(x), and every correct port failed them by about one
    %    bin width (measured: offset -0.024811 for the full lead vs -0.039892 for the
    %    slice it shipped). A golden that a correct implementation cannot pass is worse
    %    than no golden -- it sends you looking for a bug in the port.
    n1 = min(round(5 * fs), size(x, 1));
    x1 = x(1:n1, 1);

    T = struct();
    T.fs = fs;
    T.x  = x1;

    [T.iso, T.iso_offset, T.iso_freq, T.iso_bins] = Isoline_Correction(x1);
    [T.iso512, T.iso512_offset] = Isoline_Correction(x1, 512);

    for b = {'B', 'G', 'S'}
        br = b{1};
        T.(sprintf('hp_%s', br))   = ECG_High_Filter(x1, fs, 0.5, br);
        T.(sprintf('lp_%s', br))   = ECG_Low_Filter(x1, fs, 30, br);
        T.(sprintf('hplp_%s', br)) = ECG_High_Low_Filter(x1, fs, 0.5, 30, br);
        T.(sprintf('demo_%s', br)) = ECG_High_Low_Filter(x1, fs, 1, 40, br);
    end

    [T.baseline_filt, T.baseline]     = ECG_Baseline_Removal(x1, fs, 1, 0.5);
    [T.baseline_filt_t, T.baseline_t] = ECG_Baseline_Removal(x1, fs, 0.75, 0.75);

    T.notch50 = Notch_Filter(x1, fs, 50, 1);
    T.notch60 = Notch_Filter(x1, fs, 60, 1);

    chain1 = ECG_High_Low_Filter(x1, fs, 1, 40);
    chain1 = Notch_Filter(chain1, fs, 50, 1);
    [T.chain_iso, T.chain_offset] = Isoline_Correction(chain1);

    % -- Branches with no golden at all, banked here because after the licence
    %    expires they cannot be obtained again at any price. Each is a live code path
    %    that the 12-lead sweep above never enters.

    % overlap == 1: the degenerate branch that centres a window on every sample.
    [T.baseline_filt_ov1, T.baseline_ov1] = ECG_Baseline_Removal(x1, fs, 1, 1);

    % A dead lead. hist() cannot form bins when max == min, and takes a special path
    % that decides whether a flat channel comes out zeroed or NaN.
    flat = zeros(n1, 1);
    [T.iso_flat, T.iso_flat_offset] = Isoline_Correction(flat);
    const = 0.75 * ones(n1, 1);
    [T.iso_const, T.iso_const_offset] = Isoline_Correction(const);

    % The transposeflag path: a LYING vector must come back lying.
    T.hp_rowvec = ECG_High_Filter(x1.', fs, 0.5);
    T.lp_rowvec = ECG_Low_Filter(x1.', fs, 30);

    % Cutoff above Nyquist -> warn and clamp to floor(fs/2 - 1).
    T.hp_nyquist = ECG_High_Filter(x1, fs, fs);
    T.lp_nyquist = ECG_Low_Filter(x1, fs, fs);

    % The SOS matrices themselves, for both cutoff pairs ECGdeli uses. MATLAB's zp2sos
    % and scipy's zpk2sos pair a 3rd-order Butterworth's zeros DIFFERENTLY (erratum E9),
    % and since filtfilt runs per section that also changes its pad length. Pinning the
    % coefficients means a future mismatch bisects into "wrong filter design" vs "wrong
    % filtfilt" instead of presenting as an unexplained 1e-1 in the output.
    [z, p, k] = butter(3, 2 * 0.5 / fs, 'high');  T.sos_hp_qrs  = zp2sos(z, p, k);
    [z, p, k] = butter(3, 2 * 30  / fs);          T.sos_lp_qrs  = zp2sos(z, p, k);
    [z, p, k] = butter(3, 2 * 1   / fs, 'high');  T.sos_hp_demo = zp2sos(z, p, k);
    [z, p, k] = butter(3, 2 * 40  / fs);          T.sos_lp_demo = zp2sos(z, p, k);

    save(fullfile(outt1, sprintf('filtering_%dhz.mat', fs)), '-struct', 'T', '-v7');

    fprintf('  fs=%4d  n=%6d (12-lead)  n1=%5d (Tier-1, filtered from the slice)\n', ...
            fs, size(x, 1), n1);
end

fprintf('filtering goldens -> %s (Tier 2) and %s (Tier 1)\n', out, outt1);
end
