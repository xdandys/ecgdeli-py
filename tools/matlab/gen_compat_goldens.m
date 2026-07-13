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
save(fullfile(out, 'mfindpeaks.mat'), '-struct', 'S', '-v7');

%% ---------------------------------------------------------------- decimate
% THE LANDMINE. QRS_Detection computes r = floor(fs/400), so EVERY 500 Hz record
% hits r == 1. MATLAB's decimate(x,1) is an exact passthrough; scipy's
% decimate(x,1) filters and corrupts the signal.
S = struct();
t = (0:999)';
x = sin(2*pi*5*t/500) + 0.3*sin(2*pi*60*t/500);
S.x  = x;
S.r1 = decimate(x, 1);       % must equal x exactly
S.r2 = decimate(x, 2);
S.r3 = decimate(x, 3);
S.r1_is_identity = isequal(decimate(x, 1), x);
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
S.maxk = maxk([5 1 9 3 9 2], 3);             % ExtractIntervalFeaturesFromFPT
S.mink = mink([5 1 9 3 9 2], 3);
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
S.xi = (1:10)';
S.yi = [0; 2; 1; 4; 3; 5; 4; 7; 6; 8];
S.xq = (1:0.25:10)';
S.pchip = interp1(S.xi, S.yi, S.xq, 'pchip');   % ECG_Baseline_Removal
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
save(fullfile(out, 'mpadarray.mat'), '-struct', 'S', '-v7');

fprintf('compat goldens -> %s\n', out);
end


function y = sosfiltfilt_ref(sos, x)
%SOSFILTFILT_REF  Exactly how ECGdeli applies its filters: filtfilt per section.
y = x;
for s = 1:size(sos, 1)
    y = filtfilt(sos(s, 1:3), sos(s, 4:6), y);
end
end
