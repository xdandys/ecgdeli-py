function gen_snippet_goldens()
%GEN_SNIPPET_GOLDENS  Tier-1 FPT goldens for the committed snippets.
%
%   Runs the real Annotate_ECG_Multi on each 5 s snippet and saves the resulting
%   fiducial point tables. These are the committed regression net: they run in CI
%   with no network and no MATLAB, and they are what tells a future session
%   within seconds that Stage 4 or Stage 7 has regressed.
%
%   A snippet that CRASHES is still a golden -- the error is saved and the sweep
%   continues, because several ECGdeli defects manifest as throws and short
%   records are exactly where B7 lives.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
in   = fullfile(root, 'data', 'snippets');
out  = fullfile(root, 'build', 'mat', 'snippets');
if ~exist(out, 'dir'); mkdir(out); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'pristine'));
rehash;

files = dir(fullfile(in, '*.mat'));
if isempty(files)
    error('ECGdeli:noSnippets', 'no snippets in %s -- run `make snippets` first', in);
end

for k = 1:numel(files)
    name = erase(files(k).name, '.mat');
    L    = load(fullfile(in, files(k).name));
    sig  = double(L.signal);
    fs   = double(L.fs);

    S = struct('fs', fs, 'n', size(sig, 1), 'nleads', size(sig, 2));
    try
        filtered = ECG_High_Low_Filter(sig, fs, 1, 40);
        filtered = Notch_Filter(filtered, fs, 50, 1);
        [isoline, offset, ~, ~] = Isoline_Correction(filtered);

        [FPT_MultiChannel, FPT_Cell] = Annotate_ECG_Multi(isoline, fs);

        S.threw   = false;
        S.isoline = isoline;
        S.offset  = offset;
        S.FPT_MultiChannel = FPT_MultiChannel;
        for c = 1:numel(FPT_Cell)
            S.(sprintf('FPT_Cell_%02d', c)) = FPT_Cell{c};
        end
        fprintf('  %-34s %3d beats, %2d leads @%4d Hz\n', ...
                name, size(FPT_MultiChannel, 1), size(sig, 2), fs);
    catch ME
        S.threw      = true;
        S.identifier = ME.identifier;
        S.message    = ME.message;
        S.stack_name = {ME.stack.name};
        S.stack_line = [ME.stack.line];
        fprintf('  %-34s THROWS %s\n', name, ME.identifier);
    end

    save(fullfile(out, [name '.mat']), '-struct', 'S', '-v7');
end

fprintf('snippet goldens -> %s\n', out);
end
