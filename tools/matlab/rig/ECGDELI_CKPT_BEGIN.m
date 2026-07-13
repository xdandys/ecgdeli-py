function ECGDELI_CKPT_BEGIN(outdir)
%ECGDELI_CKPT_BEGIN  Arm checkpoint capture; everything lands under OUTDIR.
%
%   Pair every BEGIN with an ECGDELI_CKPT_FLUSH. Between them, all checkpoint
%   hits are buffered in memory and attributed to this one (record, lead,
%   function) -- which is why the golden driver calls the detectors directly
%   instead of going through Annotate_ECG_Multi and trying to demultiplex.

global ECGDELI_CKPT_OUTDIR ECGDELI_CKPT_BUF ECGDELI_CKPT_MAXBYTES

if ~exist(outdir, 'dir')
    mkdir(outdir);
end

ECGDELI_CKPT_OUTDIR   = outdir;
ECGDELI_CKPT_BUF      = cell(0, 2);
ECGDELI_CKPT_MAXBYTES = 64 * 1024^2;
end
