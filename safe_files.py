"""Fixed helper executed in the task container; never accepts executable model text.

Linux/POSIX only. After a path has been made canonical once (op "manifest" with resolve), every later access
refuses a symlink in any path component and refuses hard-linked files. File bytes do not pass through this
helper's output: the harness reads and writes them with the protocol's read_file and write_file. Large files are
copied inside the container (op "copy") and checked against a hash the harness keeps.

The evaluator and the operating system are the trust boundary; this does not defend against a hostile host.
"""
import base64
import hashlib
import json
import os
import stat
import sys
import uuid

MAX_FILES = 250  # one manifest; keeps the reply under the protocol's 100 KB exec output limit
CHUNK = 1 << 20


def parent(path):
    """An O_PATH-style walk: the directory fd of the path's parent and the last name, following no symlink."""
    if not path.startswith('/') or any(x in ('.', '..') for x in path.split('/')):
        raise ValueError('noncanonical absolute path')
    parts = [x for x in path.split('/') if x]
    if not parts:
        raise ValueError('root is not a file')
    fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd, parts[-1]
    except BaseException:
        os.close(fd)
        raise


def canonical(path):
    """The path with its directory part resolved once; the last component is never followed."""
    path = os.path.normpath(path)
    if not path.startswith('/'):
        raise ValueError('absolute paths only')
    head, tail = os.path.split(path)
    return os.path.join(os.path.realpath(head), tail) if tail else os.path.realpath(head)


def open_regular(dir_fd, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise ValueError('special file')
    if st.st_nlink != 1:
        os.close(fd)
        raise ValueError('hard link')
    return fd, st


def describe(dir_fd, name):
    fd, st = open_regular(dir_fd, name)
    with os.fdopen(fd, 'rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(CHUNK), b''):
            digest.update(chunk)
        end = os.fstat(f.fileno())
        if (st.st_size, st.st_mtime_ns) != (end.st_size, end.st_mtime_ns):
            raise ValueError('changed while reading')
    return {'size': st.st_size, 'mode': stat.S_IMODE(st.st_mode) & 0o777, 'sha256': digest.hexdigest()}


def under(path, prefixes):
    return any(path == x or path.startswith(x.rstrip('/') + '/') for x in prefixes)


def manifest(paths, resolve=False, limit_bytes=0, skip=()):
    """Every regular file at or under the paths, with size, mode and SHA-256. Symlinks and special files are listed
    as unsafe and not read. `over` is set, and the listing is not to be trusted, past MAX_FILES files or, when
    limit_bytes is given, past that many bytes. Sizes are added up before anything is hashed, so a folder that is
    too large is refused at once. Paths under `skip` are not looked at."""
    roots = [canonical(p) for p in paths] if resolve else list(paths)
    out = {'roots': roots, 'files': {}, 'unsafe': {}, 'missing': [], 'over': False}
    total = [0]

    def visit(path):
        if out['over'] or path in out['files'] or under(path, skip):
            return
        try:
            p, name = parent(path)
        except FileNotFoundError:
            out['missing'].append(path)
            return
        except (OSError, ValueError) as exc:
            out['unsafe'][path] = type(exc).__name__
            return
        try:
            try:
                st = os.stat(name, dir_fd=p, follow_symlinks=False)
            except FileNotFoundError:
                out['missing'].append(path)
                return
            if stat.S_ISDIR(st.st_mode):
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=p)
                try:
                    names = sorted(os.listdir(fd))
                finally:
                    os.close(fd)
                for n in names:
                    visit(path.rstrip('/') + '/' + n)
            elif stat.S_ISLNK(st.st_mode):
                out['unsafe'][path] = 'symlink'
            elif len(out['files']) >= MAX_FILES:
                out['over'] = True
            elif limit_bytes and total[0] + st.st_size > limit_bytes:
                out['over'] = True
            else:
                total[0] += st.st_size
                try:
                    out['files'][path] = describe(p, name)
                except (OSError, ValueError) as exc:
                    out['unsafe'][path] = str(exc)[:40] or type(exc).__name__
        finally:
            os.close(p)

    for root in roots:
        visit(root)
    return out


def strays(roots, known, skip=(), limit=200):
    """Files, links and special files under the roots that are not in `known`: at most `limit` of them, and whether
    there are more. Names only; nothing is read."""
    known, found, more = set(known), [], [False]

    def visit(path):
        if more[0] or under(path, skip):
            return
        try:
            p, name = parent(path)
        except (OSError, ValueError):
            return
        try:
            try:
                st = os.stat(name, dir_fd=p, follow_symlinks=False)
            except FileNotFoundError:
                return
            if stat.S_ISDIR(st.st_mode):
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=p)
                try:
                    names = sorted(os.listdir(fd))
                finally:
                    os.close(fd)
                for n in names:
                    visit(path.rstrip('/') + '/' + n)
            elif path not in known:
                if len(found) >= limit:
                    more[0] = True
                else:
                    found.append(path)
        finally:
            os.close(p)

    for root in roots:
        visit(root)
    return {'strays': found, 'more': more[0]}


def remove(paths):
    """Unlinks files, symlinks (the link, never its target), pipes and sockets. Directories are left alone."""
    removed = []
    for path in paths:
        p, name = parent(path)
        try:
            st = os.stat(name, dir_fd=p, follow_symlinks=False)
            if not stat.S_ISDIR(st.st_mode):
                os.unlink(name, dir_fd=p)
                removed.append(path)
        except FileNotFoundError:
            pass
        finally:
            os.close(p)
    return {'removed': removed}


def prepare(paths):
    """Before a restore: makes missing parent directories and clears a link standing where a file belongs."""
    for path in paths:
        folder = os.path.dirname(path)
        if not os.path.lexists(folder):
            os.makedirs(folder, exist_ok=True)
        p, name = parent(path)  # refuses a symlinked ancestor
        try:
            try:
                st = os.stat(name, dir_fd=p, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink != 1):
                os.unlink(name, dir_fd=p)
            elif stat.S_ISDIR(st.st_mode):
                # A folder standing where a file belongs: its files were removed as strays; take the empty tree away.
                for root, dirs, files in os.walk(path, topdown=False):
                    if files or os.path.islink(root):
                        raise ValueError('folder in the place of a file is not empty')
                    os.rmdir(root)
            elif not stat.S_ISREG(st.st_mode):
                raise ValueError('unsafe destination')
        finally:
            os.close(p)
    return {'prepared': len(paths)}


def chmod(modes):
    for path, mode in modes.items():
        p, name = parent(path)
        try:
            fd, _ = open_regular(p, name)
            try:
                os.fchmod(fd, int(mode) & 0o777)
            finally:
                os.close(fd)
        finally:
            os.close(p)
    return {'chmod': len(modes)}


def copy(pairs):
    """Copies regular single-link files inside the container, atomically, and returns each copy's SHA-256."""
    out = {}
    for src, dst in pairs:
        folder = os.path.dirname(dst)
        if not os.path.lexists(folder):
            os.makedirs(folder, mode=0o700, exist_ok=True)
        sp, sname = parent(src)
        dp, dname = parent(dst)
        tmp = '.mc-' + uuid.uuid4().hex
        try:
            fd, st = open_regular(sp, sname)
            digest = hashlib.sha256()
            with os.fdopen(fd, 'rb') as fin:
                try:
                    old = os.stat(dname, dir_fd=dp, follow_symlinks=False)
                    if not stat.S_ISREG(old.st_mode) or old.st_nlink != 1:
                        raise ValueError('unsafe destination')
                except FileNotFoundError:
                    pass
                out_fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dp)
                with os.fdopen(out_fd, 'wb') as fout:
                    for chunk in iter(lambda: fin.read(CHUNK), b''):
                        digest.update(chunk)
                        fout.write(chunk)
                    fout.flush()
                    os.fchmod(fout.fileno(), stat.S_IMODE(st.st_mode) & 0o777)
                    os.fsync(fout.fileno())
            os.replace(tmp, dname, src_dir_fd=dp, dst_dir_fd=dp)
            out[dst] = digest.hexdigest()
        finally:
            try:
                os.unlink(tmp, dir_fd=dp)
            except FileNotFoundError:
                pass
            os.close(sp)
            os.close(dp)
    return {'sha256': out}


def main(req):
    op = req['op']
    if op == 'manifest':
        return manifest(req['paths'], bool(req.get('resolve')), int(req.get('limit_bytes') or 0), req.get('skip') or ())
    if op == 'strays':
        return strays(req['roots'], req['known'], req.get('skip') or ())
    if op == 'remove':
        return remove(req['paths'])
    if op == 'prepare':
        return prepare(req['paths'])
    if op == 'chmod':
        return chmod(req['modes'])
    if op == 'copy':
        return copy(req['pairs'])
    raise ValueError('unknown operation')


if __name__ == '__main__':
    try:
        request = json.loads(base64.b64decode(sys.argv[1], validate=True))
        print('MC_SAFE ' + json.dumps(main(request)))
    except Exception as exc:
        print('MC_SAFE_ERROR ' + type(exc).__name__ + ' ' + str(exc)[:80])
        sys.exit(1)
