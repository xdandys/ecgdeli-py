function ECGDELI_CKPT(tag, varnames)
%ECGDELI_CKPT  Snapshot the calling function's workspace.
%
%   ECGDELI_CKPT('QRS_Detection@exit')            snapshots ALL caller locals
%   ECGDELI_CKPT('QRS_Detection@sweep', {'H'})    snapshots only the named ones
%
%   Calls to this function are the ONLY edit made to the ECGdeli source. They
%   are inserted as whole new lines by tools/matlab/instrument.py, never
%   replacing existing ones -- which is what lets `make instrument-verify`
%   prove, byte-for-byte, that stripping them reproduces the original.
%
%   When ECGDELI_CKPT_BEGIN has not been called there is no output directory,
%   so this returns immediately. That is what makes the "instrumented but
%   disabled" arm of the inertness gate (G-instr-2) meaningful.
%
%   ECGdeli has no anonymous or nested functions anywhere (grep-verified), so
%   'caller' is unambiguously the ECGdeli function's own workspace at every
%   call site -- including inside P_Detection's search_p subfunction.

global ECGDELI_CKPT_OUTDIR ECGDELI_CKPT_BUF ECGDELI_CKPT_MAXBYTES

if isempty(ECGDELI_CKPT_OUTDIR)
    return   % disabled
end
if isempty(ECGDELI_CKPT_MAXBYTES)
    ECGDELI_CKPT_MAXBYTES = 64 * 1024^2;
end

info = evalin('caller', 'whos');
s = struct();

for k = 1:numel(info)
    name = info(k).name;

    if strcmp(name, 'ans')
        continue
    end
    if nargin > 1 && ~ismember(name, varnames)
        continue
    end
    % Only classes that survive a `save -v7` round trip into scipy.io.loadmat.
    if ~ismember(info(k).class, {'double','single','logical','char','cell','struct', ...
                                 'int8','int16','int32','int64', ...
                                 'uint8','uint16','uint32','uint64'})
        continue
    end

    % Refuse loudly rather than skip. A checkpoint that silently went missing
    % resurfaces months later as an unexplained Stage-7 golden mismatch.
    if info(k).bytes > ECGDELI_CKPT_MAXBYTES
        error('ECGdeli:ckptTooBig', ...
              'checkpoint %s: variable %s is %d bytes (limit %d)', ...
              tag, name, info(k).bytes, ECGDELI_CKPT_MAXBYTES);
    end

    s.(name) = evalin('caller', name);   % copy-on-write; no real copy until save
end

ECGDELI_CKPT_BUF(end+1, 1:2) = {tag, s};
end
