function gen_stage11_goldens()
%GEN_STAGE11_GOLDENS  Bank Get_P_Morphology's PMorph/Peaks (and the two FIR-filtered
%   checkpoints) from MATLAB R2026a, before the trial licence expires 2026-08-03.
%
%   Stage 11's gate (PORTING-PLAN.md:373) is "PMorph matches exactly; Peaks to 1e-9". No
%   MATLAB golden for those outputs existed -- Get_P_Morphology is a leaf and was deferred --
%   so this script makes it. Two tiers:
%
%     Tier-1 (committed, tests/goldens/stage11/) -- the bundled example. Its signal is in the
%       submodule, so the golden stores only fs/FPT/PMorph/Peaks + one lead's filtered
%       checkpoints, staying tiny. The example alone reaches PMorph in {1,-1,-2,3,-3}.
%     Tier-2 (gitignored, tests/goldens/full/stage11/) -- one record per database, spanning
%       250/257/360/500/1000 Hz, storing the full input as well.
%
%   The two low-pass checkpoints (signalLP @15 Hz, MsignalLP @45 Hz) are RE-DERIVED here from
%   the pristine filter chain (Get_P_Morphology.m:41-62 / :214-228), not instrumented: the
%   function returns PMorph/Peaks directly (no checkpoint needed), and filtering parity is
%   Stage 2's gate. So no source instrumentation and no G-instr run is required for Stage 11.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'porting', 'original', 'ECG_Processing'));
addpath(fullfile(root, 'porting', 'original', 'Filtering'));

% -- Tier-1: the bundled example (first 5000 samples, 1000 Hz) --------------------------
ex = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
gpm_one(root, 'stage11', 'example10s', ex.signal(1:5000, :), 1000, false);

% -- Tier-2: one record per database, native sample rates -------------------------------
recs = { ...
    'ptbxl__00001_hr',  500; ...
    'ludb__1',          500; ...
    'qtdb__sel100',     250; ...
    'edb__e0103',       250; ...
    'mitdb__106',       360; ...
    'nstdb__118e06',    360; ...
    'incartdb__I01',    257; ...
    'ptbdb__s0306lre', 1000; ...
};
for k = 1:size(recs, 1)
    matf = fullfile(root, 'data', 'mat', [recs{k, 1} '.mat']);
    if ~exist(matf, 'file')
        fprintf('SKIP %s (no local mat)\n', recs{k, 1});
        continue;
    end
    R = load(matf);
    gpm_one(root, 'stage11_full', recs{k, 1}, R.signal, recs{k, 2}, true);
end

fprintf('gen_stage11_goldens: done\n');
end


function gpm_one(root, route, name, signal, fs, store_signal)
%GPM_ONE  Annotate one record, run Get_P_Morphology, and bank the result.
signal = double(signal);
fs = double(fs);

% Annotate to get the per-lead FPT cell (the exact input Get_P_Morphology takes). Filtering
% + annotation parity are Stages 2/4-10; here it only has to produce a valid FPT.
ecg = ECG_High_Low_Filter(signal, fs, 1, 40);
[~, FPT_Cell] = Annotate_ECG_Multi(ecg, fs);

% The two filtered checkpoints, re-derived from the pristine chain, stored for lead 1 only.
sigLP  = lowpass_chain(signal, fs, FPT_Cell, 15);
MsigLP = lowpass_chain(signal, fs, FPT_Cell, 45);

S = struct();
S.fs = fs;
S.fpt = FPT_Cell;                 % cell -> mat2npz emits fpt__000, fpt__001, ...
S.ckpt_lead = 1;
S.signalLP_lead  = sigLP(:, 1);
S.MsignalLP_lead = MsigLP(:, 1);
if store_signal
    S.signal = signal;
end

try
    [PMorph, Peaks] = Get_P_Morphology(signal, fs, FPT_Cell);
    S.crashed = 0;
    S.err_id = '';
    S.pmorph = PMorph;
    S.peaks = Peaks;              % cell -> peaks__000, ...
    fprintf('%-20s PMorph %dx%d, labels {%s}\n', name, size(PMorph, 1), size(PMorph, 2), ...
        num2str(unique(PMorph(:))'));
catch e
    S.crashed = 1;
    S.err_id = e.identifier;
    S.pmorph = [];
    S.peaks = {};
    fprintf('%-20s CRASH id=%s\n', name, e.identifier);
end

outdir = fullfile(root, 'build', 'mat', route);
if ~exist(outdir, 'dir'); mkdir(outdir); end
save(fullfile(outdir, [name '.mat']), '-struct', 'S', '-v7');
end


function lp = lowpass_chain(signal, fs, FPT_Cell, lpfrequency)
%LOWPASS_CHAIN  Get_P_Morphology.m:41-62 (and :214-228 for 45 Hz): baseline removal ->
%   isoline -> per-lead Remove_QRST -> equiripple FIR low-pass (SampleRate hardcoded 1000, B27).
[sig, ~] = ECG_Baseline_Removal(signal, fs, 0.3, 0.3);
[sig, ~, ~, ~] = Isoline_Correction(sig);
killed = zeros(size(sig));
for i = 1:length(FPT_Cell)
    [killed(:, i), ~] = Remove_QRST(sig(:, i), fs, FPT_Cell{i, 1});
end
d = designfilt('lowpassfir', 'PassbandFrequency', lpfrequency, ...
    'StopbandFrequency', lpfrequency + 5, 'PassbandRipple', 0.5, ...
    'StopbandAttenuation', 60, 'SampleRate', 1000, 'DesignMethod', 'equiripple');
lp = filtfilt(d, killed);
end
