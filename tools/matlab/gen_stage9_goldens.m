function gen_stage9_goldens()
%GEN_STAGE9_GOLDENS  Ground truth for Check_T_Wave and Create_Template.
%
%   Both functions are OFF the hot path -- nothing in ECGdeli calls either, so neither
%   appears in the deep-sweep instrumentation (which is built around QRS/T/P_Detection).
%   The checkpoint rig's pprobe/harvest are P_Detection-shaped too. So Stage 9 banks the
%   FULL INPUTS AND OUTPUTS of each function directly, driven across the corpus:
%
%     * Check_T_Wave returns an FPT whose columns 9-12 are integer sample positions --
%       the L point, T onset, T peak, T offset. Those four columns ARE the per-beat
%       stage checkpoints: an exact match on all of them, across thousands of leads,
%       validates the wavelet, the polarity vote, the peak refinement and the
%       delineation transitively. There is no unique/normalisation between the last
%       stage and the output for a compensating error to hide behind.
%     * Create_Template returns Template / posRpeak / ampRpeak / Template_matrix.
%
%   E11: every fixture saves the EXACT (signal, FPT) it was run on. The signal banked is
%   the *filtered* one (Check_T_Wave's header requires a filtered input), so the Python
%   gate is isolated from any upstream QRS/T-detection or filter drift -- it reads
%   MATLAB's own signal and MATLAB's own input FPT and must reproduce MATLAB's output.
%
%   DEADLINE: the MATLAB R2026a trial expires 2026-08-03. After that nothing here can be
%   re-run. The scalar-semantics group is the most irreplaceable.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out  = fullfile(root, 'build', 'mat', 'stage9');        % Tier 1 -- committed
outf = fullfile(root, 'build', 'mat', 'stage9_full');   % Tier 2 -- gitignored
if ~exist(out,  'dir'); mkdir(out);  end
if ~exist(outf, 'dir'); mkdir(outf); end

restoredefaultpath;
addpath(fullfile(root, 'build', 'matlab', 'instr'));
addpath(fullfile(root, 'build', 'matlab', 'rig'));
rehash;

fprintf('gen_stage9_goldens: Check_T_Wave + Create_Template\n');

% The Tier-1 committed set: small, diverse in rate, cut short to satisfy `make check-size`.
tier1 = {'example10s', 'mitdb__100', 'qtdb__sel100', 'ludb__data_1'};
% The Tier-2 set: everything in the fetched manifest, lead 1 (+ aVR where it exists).
tier2 = manifest_ids(root);

% Small committed fixtures first -- they land even if the long Tier-2 sweep is interrupted.
gen_semantics(out);                         % G -- the irreplaceable MATLAB scalar rules
gen_sweep(root, out,  tier1, true);         % Tier 1 -- committed units
gen_crash_and_degenerate(root, out);        % B8, <3-beat empty return, the randn path
gen_b20_reach(root, out);                   % force the S-wave L-point arm (B20)
gen_sweep(root, outf, tier2, false);        % Tier 2 -- the corpus sweep (slow)

fprintf('gen_stage9_goldens: done -> %s (Tier 1), %s (Tier 2)\n', out, outf);
end


% =========================================================================
% G -- MATLAB scalar semantics that decide a Stage 9 branch and are unbuyable
% after the deadline.
% =========================================================================
function gen_semantics(out)
S = struct();

% B14 (Check_T_Wave.m:173/191) and B21 (Create_Template.m:187) are BOTH dead because of
% `all([]) == true`. Pin the rule the deadness rests on.
S.all_empty            = double(all([]));            % 1  <- the whole reason B14 is dead
S.not_all_empty        = double(~all([]));           % 0  <- so `isempty(X) && ~all(...)` is 0
S.all_empty_lt0        = double(all([] < 0));        % 1
S.any_empty            = double(any([]));            % 0

% Create_Template.m:184 `if any(T2>=Th)` with Th=quantile(T2,0.15): quantile <= max, so
% `any` is always true and :187 (B21) never runs. Pin quantile(.,0.15) <= max.
v = [0.9 0.3 0.7 0.95 0.2 0.6 0.8];
S.quantile15           = quantile(v, 0.15);
S.max_v                = max(v);
S.q15_le_max           = double(quantile(v, 0.15) <= max(v));   % 1

% Check_T_Wave.m:167 `[amplitude,index]=sort(Dy_wave(I_ext))` -- ascending, STABLE, and
% `index` is 1-based into the argument. A tie must keep input order.
w = [0.5 -0.5 0.5 -0.2 0.5];
[S.sort_vals, S.sort_idx] = sort(w);                  % idx must be [2 4 1 3 5]

% round is ties-away-from-zero (~20 sites across both files).
S.round_half_away      = [round(2.5) round(-2.5) round(0.5) round(1.5)];

% sign(median([])) -- the NaN T_type door in Check_T_Wave's `:145` fallback.
S.sign_median_empty    = sign(median(zeros(0, 1)));   % sign(NaN) = NaN
S.median_empty         = median(zeros(0, 1));         % NaN

% B8 identifier -- re-affirm the already-banked crash/B8_create_template_default.
try
    va = 'ECG';            %#ok<NASGU>  -- exactly what :55-56 does
    x  = va{1};            %#ok<NASGU>  -- exactly what :70 does; this THROWS
    S.b8_threw = false;
catch ME
    S.b8_threw      = true;
    S.b8_identifier = ME.identifier;   % MATLAB:cellRefFromNonCell
    S.b8_message    = ME.message;
end

save(fullfile(out, 'matlab_semantics.mat'), '-struct', 'S', '-v7');
fprintf('  semantics                 %d probes (b8 id: %s)\n', ...
        numel(fieldnames(S)), getfield_or(S, 'b8_identifier', '?'));
end


% =========================================================================
% The sweep -- Check_T_Wave and Create_Template on real leads.
% =========================================================================
function gen_sweep(root, out, recs, tier1)
ncap = 0;
for r = 1:numel(recs)
    try
        [raw, fs] = load_record(root, recs{r});
    catch
        fprintf('  sweep %-34s skip (not fetched)\n', recs{r});
        continue
    end
    % Cut FIRST (E11), then filter as the demo pipeline does.
    nsec = ternary(tier1, 10, 15);
    raw = raw(1:min(round(nsec * fs), size(raw, 1)), :);
    nlead = size(raw, 2);
    leads = unique([1, min(4, nlead)]);   % lead 1, and aVR (lead 4) where 12-lead

    for lead = leads
        x = ECG_High_Low_Filter(raw(:, lead), fs, 1, 40);
        x = Isoline_Correction(x);
        try
            FPT = QRS_Detection(x, fs);
            FPT = T_Detection(x, fs, FPT);      % fills cols 9-12; input to Check_T_Wave
        catch ME
            fprintf('  sweep %-30s lead %2d  detect THREW %s\n', recs{r}, lead, ME.identifier);
            continue
        end
        if size(FPT, 1) < 4; continue; end

        S = struct('fs', fs, 'signal', x, 'FPT', FPT, 'record', recs{r}, 'lead', lead);

        % --- Check_T_Wave ---
        try
            S.ctw_FPT   = Check_T_Wave(x, fs, FPT);
            S.ctw_threw = false;
        catch ME
            S.ctw_threw      = true;
            S.ctw_identifier = ME.identifier;
            S.ctw_message    = ME.message;
        end

        % --- Create_Template: the three runnable forms ---
        S = template_probe(S, 'ct_ecg', @() Create_Template(x, fs, FPT, 'ECG'));
        S = template_probe(S, 'ct_qrs', @() Create_Template(x, fs, FPT, 'QRS'));
        S = template_probe(S, 'ct_len', @() Create_Template(x, fs, FPT, 'ECG', [80 160]));

        fn = fullfile(out, sprintf('sweep__%s__lead%02d.mat', recs{r}, lead));
        save(fn, '-struct', 'S', '-v7');
        ncap = ncap + 1;
        if ~S.ctw_threw
            fprintf('  sweep %-30s lead %2d @%4d Hz  %3d beats  ctw ok  tmpl %d\n', ...
                    recs{r}, lead, fs, size(FPT, 1), numel(S.ct_ecg_Template));
        end
    end
end
fprintf('  sweep banked %d lead-records to %s\n', ncap, out);
end


function S = template_probe(S, name, fn)
%TEMPLATE_PROBE  Bank Create_Template's four outputs (or its throw).
try
    [T, posR, ampR, M] = fn();
    S.([name '_Template'])        = T;
    S.([name '_posRpeak'])        = posR;
    S.([name '_ampRpeak'])        = ampR;
    S.([name '_Template_matrix'])  = M;
    S.([name '_threw'])           = false;
catch ME
    S.([name '_threw'])      = true;
    S.([name '_identifier']) = ME.identifier;
    S.([name '_message'])    = ME.message;
end
end


% =========================================================================
% Crash and degenerate paths.
% =========================================================================
function gen_crash_and_degenerate(root, out)
[raw, fs] = load_record(root, 'example10s');
x = Isoline_Correction(ECG_High_Low_Filter(raw(1:min(10000, size(raw,1)), 1), fs, 1, 40));
FPT = T_Detection(x, fs, QRS_Detection(x, fs));

% B8 -- the documented default call. Already banked at crash/B8_create_template_default;
% re-bank the identifier here so the Stage 9 test is self-contained.
S = struct('fs', fs, 'note', 'B8: Create_Template(sig,fs,FPT) -- documented default, unrunnable');
try
    Create_Template(x, fs, FPT);
    S.b8_threw = false;
catch ME
    S.b8_threw      = true;
    S.b8_identifier = ME.identifier;
    S.b8_message    = ME.message;
    S.b8_stack_line = [ME.stack.line];
end
save(fullfile(out, 'crash__b8_default.mat'), '-struct', 'S', '-v7');
fprintf('  crash b8_default          %s\n', getfield_or(S, 'b8_identifier', 'NO THROW'));

% Check_T_Wave `< 3` beats -> a warning and an EMPTY FPT (a non-crash).
for nb = [2 1]
    Fsmall = FPT(1:min(nb, size(FPT, 1)), :);
    Sw = struct('fs', fs, 'signal', x, 'FPT', Fsmall, 'nbeats', size(Fsmall, 1), ...
                'note', 'Check_T_Wave <3 beats -> empty FPT, no crash');
    Sw.ctw_FPT   = Check_T_Wave(x, fs, Fsmall);
    Sw.ctw_isempty = double(isempty(Sw.ctw_FPT));
    save(fullfile(out, sprintf('empty__ctw_nbeats%d.mat', size(Fsmall, 1))), '-struct', 'Sw', '-v7');
    fprintf('  ctw nbeats=%d  isempty=%d\n', size(Fsmall, 1), Sw.ctw_isempty);
end

% Create_Template on a `< 3`-beat FPT. Unlike Check_T_Wave it has no size guard, so
% `X=[RR(1:end-1),RR(2:end)]` (`:99`) is a `1x0` empty and `:102`'s `mean(X(index,1))`
% throws `badsubscript` -- the same shape rule as T_Detection's `< 3`-beat crash.
% (The `randn` early return at `:136` needs >=3 beats AND an empty preselection; it is
% not reachable from a degenerate FPT, and its Template values are random anyway, so it
% stays untestable-by-golden -- documented in PARITY.)
for nb = [1 2]
    Fsb = FPT(1:min(nb, size(FPT, 1)), :);
    Ssb = struct('fs', fs, 'signal', x, 'FPT', Fsb, 'nbeats', size(Fsb, 1), ...
                 'note', 'Create_Template <3 beats -> :102 badsubscript (no size guard)');
    try
        Create_Template(x, fs, Fsb, 'ECG');
        Ssb.sb_threw = false;
    catch ME
        Ssb.sb_threw      = true;
        Ssb.sb_identifier = ME.identifier;
        Ssb.sb_message    = ME.message;
        Ssb.sb_stack_line = [ME.stack.line];
    end
    save(fullfile(out, sprintf('crash__ct_nbeats%d.mat', size(Fsb, 1))), '-struct', 'Ssb', '-v7');
    fprintf('  ct nbeats=%d  %s\n', size(Fsb, 1), ...
            getfield_or(Ssb, 'sb_identifier', 'NO THROW'));
end
end


% =========================================================================
% B20 reach -- force the S-wave L-point arm (`:266-268`).
%
% `:263` takes the QRS-offset arm when column 8 is all nonzero. Zero column 8 (QRS
% offset) while leaving column 7 (S wave) intact, and the elseif at `:266` -- the arm
% that carries the misplaced parenthesis -- fires instead. Nothing polices column 8, so
% this is a well-typed FPT; it is exactly the fixed-arm's negative-control door.
% =========================================================================
function gen_b20_reach(root, out)
[raw, fs] = load_record(root, 'example10s');
x = Isoline_Correction(ECG_High_Low_Filter(raw(1:min(10000, size(raw,1)), 1), fs, 1, 40));
FPT = T_Detection(x, fs, QRS_Detection(x, fs));
FPT(:, 8) = 0;                     % QRS offset absent -> the elseif (S-wave) arm is taken

S = struct('fs', fs, 'signal', x, 'FPT', FPT, ...
           'note', 'B20: col 8 zeroed -> Check_T_Wave.m:266-268 S-wave L-point arm');
S.ctw_FPT = Check_T_Wave(x, fs, FPT);
% Prove the arm was taken: with col 8 zeroed and col 7 nonzero, the L point (col 9) must
% be nonzero for every beat and must have used k=0.55 on the S wave.
S.col7_all_nonzero  = double(all(FPT(:, 7) ~= 0));
S.col8_all_zero     = double(all(FPT(:, 8) == 0));
S.lpoint_all_nonzero = double(all(S.ctw_FPT(:, 9) ~= 0));
save(fullfile(out, 'b20__sw_lpoint_arm.mat'), '-struct', 'S', '-v7');
fprintf('  b20 reach  col7!=0:%d col8==0:%d L!=0:%d\n', ...
        S.col7_all_nonzero, S.col8_all_zero, S.lpoint_all_nonzero);
end


% =========================================================================
% helpers
% =========================================================================
function ids = manifest_ids(root)
recs = jsondecode(fileread(fullfile(root, 'data', 'manifest.json')));
if ~iscell(recs); recs = num2cell(recs); end
ids = cell(1, numel(recs));
for k = 1:numel(recs); ids{k} = recs{k}.id; end
end


function [sig, fs] = load_record(root, rec)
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
error('gen_stage9:no_record', 'record %s is not in data/manifest.json', rec);
end


function v = getfield_or(S, f, dflt)
if isfield(S, f); v = S.(f); else; v = dflt; end
end


function v = ternary(c, a, b)
if c; v = a; else; v = b; end
end
