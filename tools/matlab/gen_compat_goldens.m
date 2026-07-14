function gen_compat_goldens()
%GEN_COMPAT_GOLDENS  Stage-1 goldens: every MATLAB primitive whose NumPy
%                    translation is silently wrong.
%
%   Minutes of MATLAB, and the highest-value artefact in the project. If
%   compat.py is wrong, nothing downstream is right -- and after the trial
%   license expires (2026-08-03) none of this can be regenerated.
%
%   Inputs are chosen ADVERSARIALLY, not representatively: exact .5 boundaries,
%   plateaus, ties, NaN, empty, single-element, and both even and odd kernel
%   lengths. A golden built from benign inputs would agree with the naive NumPy
%   translation and prove nothing.
%
%   Everything here is deterministic (ECGdeli has exactly one randn, on a dead
%   path), so golden-file validation is sound.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'compat');
if ~exist(out, 'dir'); mkdir(out); end

FS = [250, 257, 360, 500, 1000];   % every native rate in the corpus

%% ---------------------------------------------------------------- round
% MATLAB rounds half AWAY FROM ZERO; numpy uses banker's rounding.
% round(2.5)=3 in MATLAB, 2 in numpy. Used ~60x for sample windows, and .5
% lands exactly on the boundary constantly -- round((Bound_A+Bound_B)/2) with
% integer bounds of opposite parity, round(median(...)) over an even count.
S = struct();
S.x = [-2.5, -1.5, -0.5, -0.4, 0, 0.4, 0.5, 1.5, 2.5, 3.5, 4.5, ...
       0.49999999999999994, 2.675, 1.005, -0.5000000000000001, 1e15 + 0.5]';
S.y = round(S.x);
S.halves = (-5.5:1:5.5)';
S.halves_rounded = round(S.halves);
save(fullfile(out, 'mround.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- quantile
% MATLAB's quantile is HAZEN and OMITS NaN. numpy's default is linear and
% propagates NaN. quantile(1:4, 0.25) is 1.5 in MATLAB, 1.75 in numpy.
S = struct();
S.v4      = (1:4)';
S.v4_q    = quantile((1:4)', [0.05 0.25 0.5 0.75 0.95 0.98 0.99])';
S.v5      = (1:5)';
S.v5_q    = quantile((1:5)', [0.05 0.25 0.5 0.75 0.95 0.98 0.99])';
S.v1      = 42;
S.v1_q    = quantile(42, [0.25 0.5 0.95])';
S.vnan    = [1; NaN; 3; 4; NaN; 6];
S.vnan_q  = quantile([1; NaN; 3; 4; NaN; 6], [0.25 0.5 0.75 0.95])';
% end-clamping: outside [1/(2n), 1-1/(2n)] Hazen clamps to the extremes
S.vclamp  = [10; 20; 30]';
S.vclamp_q = quantile([10; 20; 30], [0.001 0.01 0.5 0.99 0.999])';
S.probs   = [0.05 0.25 0.5 0.75 0.95 0.98 0.99];
save(fullfile(out, 'mquantile.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- std / var
% MATLAB defaults to ddof=1; numpy to ddof=0.
S = struct();
S.v        = [2; 4; 4; 4; 5; 5; 7; 9];
S.std_v    = std(S.v);
S.var_v    = var(S.v);
S.single   = 7;
S.std_1    = std(7);          % 0, not NaN
S.mat      = [1 2; 3 5; 8 13];
S.std_cols = std(S.mat);
save(fullfile(out, 'mstd.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- hist (legacy)
% ECGdeli's Isoline_Correction uses the LEGACY hist(v,n): bins are RIGHT-closed
% (a,b]. np.histogram is LEFT-closed [a,b). Values landing exactly on an edge --
% which they do, constantly, on quantised ADC data -- go to the other bin.
S = struct();
x = [0 1 1 2 2 2 3 3 3 3 4 5 5 6 7 8 9 10]';
S.x = x;
[S.n10, S.c10] = hist(x, 10);
[S.n7,  S.c7]  = hist(x, 7);
edge = [0 0.5 1 1.5 2 2.5 3]';   % values sitting exactly on bin boundaries
S.edge = edge;
[S.n_edge, S.c_edge] = hist(edge, 6);
% CONSTANT vector -- a dead/flat lead. Isoline_Correction.m:75 runs hist PER LEAD
% and real records do contain dead leads, so this is reachable on the hot path.
% The naive port divides by (max - min) = 0; hist.m instead widens the range to
% [v - floor(n/2) - 0.5, v + ceil(n/2) - 0.5], which lands the constant exactly on
% a bin CENTRE -- so the mode is the constant, the isoline offset is the constant,
% and the corrected lead comes out exactly zero rather than NaN.
S.flat = [5; 5; 5; 5];
[S.n_flat, S.c_flat] = hist(S.flat, 6);
S.flat_neg = [-2.5; -2.5; -2.5];
[S.n_flat_neg, S.c_flat_neg] = hist(S.flat_neg, 5);
save(fullfile(out, 'mhist.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- conv 'same'
% MATLAB's offset is len(h)//2; numpy's is (len(h)-1)//2. They differ whenever
% len(h) is EVEN -- and P_Detection's Gaussian low-pass kernel has length
% round(8*sigma), which IS even at fs=500. This is a live one-sample shift.
S = struct();
x = (1:20)';
S.x = x;
S.h_odd  = [1; 2; 3];
S.h_even = [1; 2; 3; 4];
S.same_odd  = conv(x, S.h_odd,  'same');
S.same_even = conv(x, S.h_even, 'same');
S.full_even = conv(x, S.h_even, 'full');
save(fullfile(out, 'mconv_same.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- findpeaks
% On a plateau MATLAB returns the FIRST index; scipy returns the middle.
S = struct();
x = [0 1 2 2 2 1 0 3 3 0 1 0 5 4 5 0]';
S.x = x;
[S.pks, S.locs] = findpeaks(x);
y = [0 1 0 1 0 1 0]';
S.y = y;
[S.pks_y, S.locs_y] = findpeaks(y);
% Plateau at the signal EDGE: MATLAB never reports an endpoint as a peak, not
% even a flat one that is locally maximal.
z = [3 3 1 0 2 2 2 0 1 4 4]';
S.z = z;
[S.pks_z, S.locs_z] = findpeaks(z);
save(fullfile(out, 'mfindpeaks.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------- findpeaks WITH OPTIONS  ★
% GOLDEN GAP, closed 2026-07-13. mfindpeaks.mat above covers only the bare
% two-output form. But Get_P_Morphology.m:92,96,102,105,122,254,256,291,293
% uses the FOUR-output form, with an explicit location vector and
% 'MinPeakProminence' / 'SortStr','descend' / 'MinPeakDistance'.
%
% MATLAB's PROMINENCE and half-prominence WIDTH definitions differ from
% scipy.signal.peak_prominences / peak_widths in their reference-interval and
% interpolation conventions, and nothing in the project pinned them. This is the
% same class of risk that designfilt was -- except designfilt was retired in
% Stage 0 and this was not. Stage 11 consumes it; only a live MATLAB can make it.
S = struct();
n = 200;
t = (1:n)';                                  % 1-based, as Get_P_Morphology passes
sig = 0.02*sin(2*pi*t/n) ...
    + 0.30*exp(-((t- 30)/4).^2) ...          % tall and narrow
    + 0.12*exp(-((t- 70)/9).^2) ...          % medium and wide
    + 0.004*exp(-((t-100)/3).^2) ...         % BELOW the 0.005 prominence cut
    + 0.20*exp(-((t-140)/6).^2) ...
    + 0.18*exp(-((t-152)/5).^2) ...          % inside MinPeakDistance 15 of the last
    + 0.09*exp(-((t-180)/7).^2);
S.x   = sig;
S.loc = t;

[S.prom_pks, S.prom_locs, S.prom_w, S.prom_prom] = ...
    findpeaks(sig, t, 'MinPeakProminence', 0.005);

[S.desc_pks, S.desc_locs, S.desc_w, S.desc_prom] = ...
    findpeaks(sig, t, 'MinPeakProminence', 0.005, 'SortStr', 'descend');

[S.dist_pks, S.dist_locs, S.dist_w, S.dist_prom] = ...
    findpeaks(sig, t, 'MinPeakProminence', 0.005, ...
              'MinPeakDistance', 15, 'SortStr', 'descend');

[S.bare_pks, S.bare_locs] = findpeaks(sig);  % same signal, bare form, for contrast
save(fullfile(out, 'mfindpeaks_prom.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- decimate
% THE LANDMINE. QRS_Detection computes r = floor(fs/400), so EVERY 500 Hz record
% hits r == 1. MATLAB's decimate(x,1) is an exact passthrough; scipy's
% decimate(x,1) filters and corrupts the signal.
%
% THE SECOND LANDMINE (added 2026-07-13, erratum E6). decimate does NOT keep
% y(1:r:end). decimate.m computes a START OFFSET
%
%     nbeg = r - (r*ceil(nd/r) - nd);   odata = odata(nbeg:r:nd);
%
% which depends on the signal LENGTH, not just on r. For nd=1000, r=2 it is 2,
% i.e. a 0-based offset of 1 -- and r=2 is exactly what fs=1000 produces
% (r = floor(fs/400)). A naive y[::r] therefore shifts EVERY R peak by one
% sample on every 1000 Hz record. It is adversarial in the worst way: at r=3
% nbeg happens to be 1, so the naive slice is RIGHT there, and a golden that
% only tested r=3 would green-light the bug.
%
% Sweeping nd over {999, 1000, 1001} x r over {1..4} pins every residue of
% nd mod r, so the formula is measured rather than inferred.
S = struct();
t = (0:999)';
x = sin(2*pi*5*t/500) + 0.3*sin(2*pi*60*t/500);
S.x  = x;
S.r1 = decimate(x, 1);       % must equal x exactly
S.r2 = decimate(x, 2);
S.r3 = decimate(x, 3);
S.r1_is_identity = isequal(decimate(x, 1), x);

for nd = [999, 1000, 1001]
    tt = (0:nd-1)';
    xx = sin(2*pi*5*tt/500) + 0.3*sin(2*pi*60*tt/500) + 0.05*tt/nd;
    S.(sprintf('x_%d', nd)) = xx;
    for r = 1:4
        S.(sprintf('dec_%d_%d', nd, r)) = decimate(xx, r);
        % The zero-phase filtered signal BEFORE downsampling. Not something
        % decimate returns -- reconstructed here so that a Python mismatch can be
        % bisected into "the Chebyshev filter is wrong" vs "the phase is wrong",
        % which are otherwise indistinguishable from the decimated output alone.
        if r == 1
            S.(sprintf('filt_%d_%d', nd, r)) = xx;
        else
            [bb, aa] = cheby1(8, 0.05, 0.8/r);
            S.(sprintf('filt_%d_%d', nd, r)) = filtfilt(bb, aa, xx);
        end
    end
end
save(fullfile(out, 'mdecimate.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- wextend
S = struct();
x = (1:10)';
S.x  = x;
S.r3 = wextend(1, 'sp0', x, 3, 'r');
S.l4 = wextend(1, 'sp0', x, 4, 'l');
S.b2 = wextend(1, 'sp0', x, 2, 'b');
save(fullfile(out, 'wextend_sp0.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- swt
% pywt.swt returns COARSEST-FIRST; MATLAB's swd(k,:) is coeffs[L-k][1].
% Three flavours, one per detector.
S = struct();
n = 256;
t = (0:n-1)';
x = sin(2*pi*3*t/n) + 0.5*sin(2*pi*17*t/n) + 0.1*t/n;
S.x = x;

[swa, swd] = swt(x, 4, 'haar');            % QRS_Detection
S.haar_swa = swa; S.haar_swd = swd;

[swa, swd] = swt(x, 5, 'rbio3.3');         % T_Detection
S.rbio_swa = swa; S.rbio_swd = swd;

g = [0, -2, 2, 0];                         % P_Detection: custom quadratic spline,
h = [1/8, 3/8, 3/8, 1/8];                  % unnormalized
[swa, swd] = swt(x, 4, h, g);
S.qspline_swa = swa; S.qspline_swd = swd;
S.qspline_h = h; S.qspline_g = g;
save(fullfile(out, 'mswt.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- fspecial
% Image Processing Toolbox. P_Detection's band-pass. The kernel lengths are the
% real ones: 2*round(4*sigma)+1 for the high-pass, round(8*sigma) for the
% low-pass -- the latter is EVEN at some rates, which is what makes mconv_same
% matter.
S = struct();
S.fs = FS;
for k = 1:numel(FS)
    fs = FS(k);

    sigma_hp = fs / (2*pi*1);                       % highpass_frequency = 1 Hz
    len_hp   = 2*round(4*sigma_hp) + 1;
    S.(sprintf('hp_sigma_%d', fs)) = sigma_hp;
    S.(sprintf('hp_len_%d',   fs)) = len_hp;
    S.(sprintf('hp_h_%d',     fs)) = fspecial('gaussian', [len_hp, 1], sigma_hp);

    sigma_lp = fs / (2*pi*15);                      % lowpass_frequency = 15 Hz
    len_lp   = round(8*sigma_lp);
    S.(sprintf('lp_sigma_%d', fs)) = sigma_lp;
    S.(sprintf('lp_len_%d',   fs)) = len_lp;
    S.(sprintf('lp_iseven_%d', fs)) = mod(len_lp, 2) == 0;
    S.(sprintf('lp_h_%d',     fs)) = fspecial('gaussian', [len_lp, 1], sigma_lp);
end
save(fullfile(out, 'fspecial_gaussian.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- sort / sortrows / dsearchn
S = struct();
v = [3; 1; 2; 1; 3; 1];
S.v = v;
[S.sorted, S.idx] = sort(v);                 % MATLAB's sort is STABLE
A = [1 5; 2 5; 3 4; 4 5; 5 4];
S.A = A;
S.sortrows_desc = sortrows(A, [-2 -1]);      % the key order P_Detection uses
S.pts = [1; 4; 9; 16];
S.qry = [2; 5; 10; 3];
S.dsearchn = dsearchn(S.pts, S.qry);
% Exact TIE: 5 is equidistant from 0 and 10. Which index wins is undocumented,
% so measure it rather than guess.
S.tie_pts = [0; 10];
S.tie_qry = 5;
S.dsearchn_tie = dsearchn(S.tie_pts, S.tie_qry);

% maxk/mink. The input literal was previously computed but never SAVED, forcing
% the Python test to transcribe it from this file. Save it.
S.kv   = [5 1 9 3 9 2];
S.maxk = maxk(S.kv, 3);                      % ExtractIntervalFeaturesFromFPT
S.mink = mink(S.kv, 3);
% ...with NaN, along dim 2 -- which is the ACTUAL call at
% ExtractIntervalFeaturesFromFPT.m:71: maxk(squeeze(FPT_mat(:,C,:)), 2, 2).
% Those are FPT columns, and NaN is the FPT's "detection failed" sentinel (§4.1),
% so NaN is not hypothetical here. MATLAB sorts NaN LAST in both maxk and mink;
% np.sort(x)[::-1] puts NaN FIRST.
S.knan      = [3 NaN 7 1; NaN NaN 2 5; 8 6 4 NaN];
S.maxk_nan2 = maxk(S.knan, 2, 2);
S.mink_nan2 = mink(S.knan, 2, 2);
save(fullfile(out, 'msort.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- butter / zp2sos / filtfilt
S = struct();
n = 2000;  % long enough that the filtfilt edge transients are fully inside
t = (0:n-1)';
x = sin(2*pi*1.3*t/500) + 0.4*sin(2*pi*47*t/500) + 0.2;
S.x = x;
for k = 1:numel(FS)
    fs = FS(k);
    [z, p, g] = butter(3, 0.5/(fs/2), 'high');
    sos = zp2sos(z, p, g);
    S.(sprintf('hp_sos_%d', fs)) = sos;
    S.(sprintf('hp_out_%d', fs)) = sosfiltfilt_ref(sos, x);

    [z, p, g] = butter(3, 30/(fs/2), 'low');
    sos = zp2sos(z, p, g);
    S.(sprintf('lp_sos_%d', fs)) = sos;
    S.(sprintf('lp_out_%d', fs)) = sosfiltfilt_ref(sos, x);
end
save(fullfile(out, 'mfiltfilt.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- smooth / pchip
S = struct();
x = [1; 3; 2; 5; 4; 6; 5; 8; 7; 9];
S.x = x;
S.smooth5 = smooth(x, 5);                    % Curve Fitting Toolbox moving average
S.smooth3 = smooth(x, 3);
% EVEN span. MATLAB silently forces the span DOWN to the nearest odd number, so
% smooth(x,4) must equal smooth(x,3) exactly.
S.smooth4 = smooth(x, 4);
S.xi = (1:10)';
S.yi = [0; 2; 1; 4; 3; 5; 4; 7; 6; 8];
S.xq = (1:0.25:10)';
S.pchip = interp1(S.xi, S.yi, S.xq, 'pchip');   % ECG_Baseline_Removal
% EXTRAPOLATING. The golden above never leaves [xi(1), xi(end)], but
% ECG_Baseline_Removal.m:92 does: its `center` vector holds window CENTRES, which
% start at ~half a window in and stop ~half a window short of L, so pchip is asked
% for 1..L and extrapolates with the end cubic at BOTH ends.
S.xq_ext = (-2:0.5:13)';
S.pchip_ext = interp1(S.xi, S.yi, S.xq_ext, 'pchip', 'extrap');
save(fullfile(out, 'msmooth_pchip.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- pca + mahal
% P_Detection uses pca(...,'NumComponents',1) + mahal(score,score). That reduces
% in closed form to (s - mean(s)).^2 / var(s, ddof=1) -- so no sklearn. The PCA
% sign convention is irrelevant because the score is only ever used squared.
S = struct();
A = abs([1 2 3 4; 2 4 6 8.5; 1 1 1 1; 3 5 7 9; 0.5 1 1.5 2; 9 1 2 3]);
S.A = A;
[coeff, score] = pca(A, 'NumComponents', 1);
S.coeff = coeff;
S.score = score;
S.mahal = mahal(score, score);
S.closed_form = (score - mean(score)).^2 / var(score);   % must equal S.mahal
save(fullfile(out, 'mpca_mahal.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- designfilt  ★
% THE PRIZE. Get_P_Morphology.m:56 and :224 both hardcode 'SampleRate', 1000 --
% they IGNORE the samplerate argument (bug B27). And lpfrequency only ever takes
% the values 15 and 45. So there are EXACTLY TWO FIR tap vectors in the entire
% project, identical for every record and every sample rate.
%
% PORTING-PLAN §9 lists reproducing designfilt as the top-severity technical risk
% and Stage 11 defers it to last. Dumping the taps here retires that risk in ten
% seconds: the port pins these coefficients instead of trying to re-derive
% MATLAB's equiripple design.
S = struct();
for lpfrequency = [15, 45]
    f = designfilt('lowpassfir', ...
                   'PassbandFrequency',   lpfrequency, ...
                   'StopbandFrequency',   lpfrequency + 5, ...
                   'PassbandRipple',      0.5, ...
                   'StopbandAttenuation', 60, ...
                   'SampleRate',          1000, ...      % hardcoded upstream (B27)
                   'DesignMethod',        'equiripple');
    S.(sprintf('taps_%d', lpfrequency))  = f.Coefficients(:);
    S.(sprintf('order_%d', lpfrequency)) = numel(f.Coefficients) - 1;
end
S.note = 'B27: SampleRate is hardcoded to 1000 in Get_P_Morphology; taps are record-independent';
save(fullfile(out, 'designfilt_taps.mat'), '-struct', 'S', '-v7');
fprintf('designfilt: %d taps @15Hz, %d taps @45Hz\n', ...
        numel(S.taps_15), numel(S.taps_45));

%% ---------------------------------------------------------------- padarray
S = struct();
S.x  = (1:6)';
S.pre_post_sym  = padarray(S.x, 2, 'symmetric', 'both');
S.pre_post_rep  = padarray(S.x, 2, 'replicate', 'both');
S.pre_post_zero = padarray(S.x, 2, 0, 'both');
% One-sided, with a SCALAR pad value. Get_P_Morphology.m:86 calls
%   padarray(signalLP(1:qrs_on, lead), 25, signalLP(1, lead), 'pre')
% -- neither 'both' nor a named mode, so the three cases above miss it entirely.
S.pre_scalar  = padarray(S.x, 2, 7, 'pre');
S.post_scalar = padarray(S.x, 3, -1, 'post');
S.pre_rep     = padarray(S.x, 2, 'replicate', 'pre');
save(fullfile(out, 'mpadarray.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- nanmean
% T_Detection.m:201 and :508 use nanmean. numpy's nanmean emits a RuntimeWarning
% and returns NaN on an all-NaN slice; MATLAB returns NaN SILENTLY. The value
% agrees -- it is the warning that would turn into noise (or, under -W error, a
% crash) across thousands of beats.
S = struct();
S.v        = [1; NaN; 3; NaN; 5];
S.mean_v   = nanmean(S.v);
S.allnan   = [NaN; NaN; NaN];
S.mean_all = nanmean(S.allnan);      % NaN, no warning
S.empty_q  = quantile([], 0.5);      % NaN
S.allnan_q = quantile([NaN; NaN], [0.25 0.5 0.75])';
save(fullfile(out, 'mnanmean.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- median
% Added in Stage 7. T_Detection.m:253 and :256-261 take the median of an IQR
% selection with NO empty-guard -- and that selection is EMPTY on 178 of the 1849
% corpus lead-records. sign(NaN+NaN+NaN+NaN) is NaN, `if T_type>0` is then FALSE,
% and every beat silently takes the negative-T arm. That is B23, and it rides
% entirely on this call returning NaN *quietly*: numpy returns NaN too, but warns,
% so under -W error the port would crash where MATLAB shrugs.
%
% Note the ASYMMETRY, which is why median needs its own primitive rather than being
% waved through as "numpy agrees": quantile/min/max OMIT NaN, median PROPAGATES it.
S = struct();
S.empty_col      = median(zeros(0, 1));    % NaN, silently
S.empty_2col     = median(zeros(0, 2));    % 1x0
S.nan_propagates = median([NaN 1 2]);      % NaN -- median does NOT omit
S.even_count     = median([1 2 3 4]);      % 2.5 -- the mean of the two middles
S.odd_count      = median([3 1 2]);        % 2
S.single         = median(7);              % 7
save(fullfile(out, 'mmedian.mat'), '-struct', 'S', '-v7');

fprintf('compat goldens -> %s\n', out);
end


function y = sosfiltfilt_ref(sos, x)
%SOSFILTFILT_REF  Exactly how ECGdeli applies its filters: filtfilt per section.
y = x;
for s = 1:size(sos, 1)
    y = filtfilt(sos(s, 1:3), sos(s, 4:6), y);
end
end
