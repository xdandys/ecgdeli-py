function tags = ECGDELI_CKPT_FLUSH()
%ECGDELI_CKPT_FLUSH  Write the buffered checkpoints, one .mat per tag, and disarm.
%
%   Returns the cellstr of tags that actually fired -- `make goldens-audit`
%   collects these and asserts every tag declared in checkpoints.toml fired at
%   least once. A tag that never fires is a checkpoint you think you have and
%   don't.
%
%   Single-hit tags (function exits) are saved with their MATLAB variable names
%   verbatim, so a golden's keys read exactly like the source: Dx, R_Cell, FPT.
%   Multi-hit tags (in-loop sites such as the (j,H) threshold sweep) are saved
%   as 1xK cells plus n_hits; mat2npz.py expands those to Bound_A__000, ...

global ECGDELI_CKPT_OUTDIR ECGDELI_CKPT_BUF

tags = {};
if isempty(ECGDELI_CKPT_OUTDIR)
    return
end

outdir = ECGDELI_CKPT_OUTDIR;
buf    = ECGDELI_CKPT_BUF;

if ~isempty(buf)
    tags = unique(buf(:, 1), 'stable');

    for t = 1:numel(tags)
        tag  = tags{t};
        hits = buf(strcmp(buf(:, 1), tag), 2);

        S = struct();
        if numel(hits) == 1
            S = hits{1};
        else
            names = {};
            for h = 1:numel(hits)
                names = [names; fieldnames(hits{h})]; %#ok<AGROW>
            end
            names = unique(names);

            for n = 1:numel(names)
                col = cell(1, numel(hits));
                for h = 1:numel(hits)
                    if isfield(hits{h}, names{n})
                        col{h} = hits{h}.(names{n});
                    else
                        col{h} = [];   % this hit took a branch that never set it
                    end
                end
                S.(names{n}) = col;
            end
            S.n_hits = numel(hits);
        end

        f = fullfile(outdir, [strrep(tag, '@', '__') '.mat']);
        if isempty(fieldnames(S))
            S.ckpt_empty = true;   % the site fired but every local was filtered out
        end
        save(f, '-struct', 'S', '-v7');
    end
end

ECGDELI_CKPT_OUTDIR = [];   % disarm
ECGDELI_CKPT_BUF    = cell(0, 2);
end
