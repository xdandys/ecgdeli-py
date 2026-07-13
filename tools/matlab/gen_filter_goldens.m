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
%     filtering/     12 leads, Tier 2, gitignored
%     filtering_t1/  lead 1 only, 5 s, Tier 1, committed (§6.3: committed
%                    intermediates are single-lead, because it is the 12-lead
%                    arrays that blow the 1 MiB budget)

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

    % Tier 1: lead 1, 5 s. Long enough that the filtfilt edge transients are
    % actually inside the window -- at 250 Hz a 1 s slice is only 250 samples,
    % which is thin for the very padlen/padtype behaviour these goldens exist to
    % pin. The full 12-lead x 5-rate x 3-branch set above is where Stage 2's gate
    % runs; this is the committed tripwire.
    n1 = min(round(5 * fs), size(x, 1));
    T = struct();
    for f = fieldnames(S)'
        name = f{1};
        v = S.(name);
        if isnumeric(v) && size(v, 1) == size(x, 1)
            T.(name) = v(1:n1, 1);
        end
    end
    T.fs = fs;
    T.iso_offset = S.iso_offset(1);
    T.chain_offset = S.chain_offset(1);
    save(fullfile(outt1, sprintf('filtering_%dhz.mat', fs)), '-struct', 'T', '-v7');

    fprintf('  fs=%4d  n=%6d  12-lead + Tier-1 lead-1 slice written\n', fs, size(x, 1));
end

fprintf('filtering goldens -> %s (Tier 2) and %s (Tier 1)\n', out, outt1);
end
