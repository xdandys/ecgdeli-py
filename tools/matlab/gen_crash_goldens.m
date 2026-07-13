function gen_crash_goldens()
%GEN_CRASH_GOLDENS  Capture the exact way ECGdeli fails.
%
%   Several registered defects manifest as thrown errors rather than wrong
%   numbers. Under D1 (bug-for-bug fidelity) those throws are part of the
%   specification: the port must raise in the same place, for the same reason.
%
%   The exact MException identifier and message are UNGUESSABLE once the trial
%   license expires on 2026-08-03, and Stages 4/6/7/9 all have gates that assert
%   them. Minutes of MATLAB now, or a permanently unverifiable gate later.
%
%   Every probe is wrapped: a probe that DOESN'T throw is itself a finding, and
%   is recorded as such rather than silently passing.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'crash');
if ~exist(out, 'dir'); mkdir(out); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'pristine'));
rehash;

L   = load(fullfile(root, 'porting', 'original', 'Example', 's0273lre_signal.mat'));
ecg = L.signal(:, 1);
Fs  = 1000;

clean = ECG_High_Low_Filter(ecg, Fs, 1, 40);
clean = Notch_Filter(clean, Fs, 50, 1);
clean = Isoline_Correction(clean);
FPT   = QRS_Detection(clean, Fs);

% -- B7: rms_Dx_base is never preallocated. For a signal under 4 s, n2 = -1 and
%    the `if ~n2` guard picks the wrong branch -> "Undefined variable".
probe(out, 'B7_short_signal', ...
      'QRS_Detection on a <4 s signal (rms_Dx_base never preallocated)', ...
      @() QRS_Detection(clean(1:3000), Fs));

% -- B15: T_Detection:478 hardcodes Dx(...,5) where lvl is meant. Below ~224 Hz
%    the wavelet has fewer than 5 levels, so this indexes past the array.
sig200 = resample(clean, 200, 1000);
FPT200 = QRS_Detection(sig200, 200);
probe(out, 'B15_low_samplerate', ...
      'T_Detection at fs=200 Hz (hardcoded Dx(...,5) exceeds the level count)', ...
      @() T_Detection(sig200, 200, FPT200));

% -- B3: Sync_R_Peaks has no isempty(M) guard, unlike both of its siblings.
probe(out, 'B3_sync_r_peaks_empty', ...
      'Sync_R_Peaks with no acceptable beat (missing isempty(M) guard)', ...
      @() Sync_R_Peaks({zeros(0, 13), zeros(0, 13), zeros(0, 13)}, Fs));

% -- B8: `if isempty(varargin), varargin='ECG'; end` turns varargin into a char
%    array; the next varargin{1} throws. The DOCUMENTED default call cannot run.
probe(out, 'B8_create_template_default', ...
      'Create_Template(sig,fs,FPT) -- the documented default call', ...
      @() Create_Template(clean, Fs, FPT));

% -- B1: Sync_Channels calls Sync_Class, which does not exist anywhere in the
%    repo. The function cannot run at all. Nothing calls it.
probe(out, 'B1_sync_channels', ...
      'Sync_Channels (calls the nonexistent Sync_Class)', ...
      @() Sync_Channels({FPT, FPT, FPT}, Fs));

% -- B7 (second site), CORRECTED. Remove_QRS_single:99 really does lack the
%    i<size(FPT,1) guard that its own branch 3 (:117) has. But the register's
%    claim that "a single-beat FPT throws" is imprecise, and the goldens below
%    record what actually happens instead of what the register predicted.
%
%    Line 99 lives in the `FPT(i,6)-Remove_L < 1` branch, and for i==1
%    Remove_L = round(FPT(1,6)/6). So reaching it needs
%        R - round(R/6) < 1   <=>   R == 0
%    i.e. only an FPT row carrying the "not detected" sentinel in the R column.
%    A single beat at a plausible R (457) takes branch 3 and returns cleanly.
probe(out, 'B7b_remove_qrs_single_real_beat', ...
      'Remove_QRS_single, single-beat FPT with a REAL R (457): takes the guarded branch', ...
      @() Remove_QRS_single(clean, Fs, FPT(1, :)));

FPT_r0 = FPT(1, :); FPT_r0(6) = 0;   % R = 0: the "not detected" sentinel
probe(out, 'B7b_remove_qrs_single_r_zero', ...
      'Remove_QRS_single, single-beat FPT with R=0: reaches the unguarded :99', ...
      @() Remove_QRS_single(clean, Fs, FPT_r0));

% -- Not a crash, a WARNING path: all(abs(signal)<eps) returns an empty FPT.
%    Real dead leads exist, so this is a live branch, not a curiosity.
probe(out, 'flat_lead', ...
      'QRS_Detection on an all-zero lead (early return, empty FPT)', ...
      @() QRS_Detection(zeros(10000, 1), Fs));

fprintf('crash goldens -> %s\n', out);
end


function probe(out, name, description, fn)
%PROBE  Run FN and record whatever it does -- throw or not.
S = struct('name', name, 'description', description);
try
    result   = fn();
    S.threw  = false;
    S.result_size = size(result);
    S.result_isempty = isempty(result);
    % Deliberately NOT saving the result array. These goldens exist to pin the
    % EXCEPTION -- identifier, message, stack. A probe that returns normally is
    % pinned by its shape and emptiness; storing its full 115k-sample signal
    % would eat the entire 1 MiB Tier-1 budget to say nothing extra.
    fprintf('  %-32s no throw (result %dx%d)\n', name, size(result, 1), size(result, 2));
catch ME
    S.threw      = true;
    S.identifier = ME.identifier;
    S.message    = ME.message;
    S.stack_name = {ME.stack.name};
    S.stack_line = [ME.stack.line];
    fprintf('  %-32s THROWS %s\n', name, ME.identifier);
end
save(fullfile(out, [name '.mat']), '-struct', 'S', '-v7');
end
