import pyzipper, subprocess, os, sys, tempfile, stat
msg = sys.argv[1] if len(sys.argv) > 1 else 'update'
with pyzipper.AESZipFile('/tmp/repo/token.zip') as z:
    z.setpassword(b'eveningstar'); tok = z.read('token.txt').decode().strip()
ask = tempfile.NamedTemporaryFile('w', suffix='.sh', delete=False); ask.write('#!/bin/sh\necho "$GH_T_X"\n'); ask.close(); os.chmod(ask.name, 0o700)
env = dict(os.environ, GIT_ASKPASS=ask.name, GH_T_X=tok, GIT_USERNAME='x-access-token', GIT_TERMINAL_PROMPT='0')
def run(*a):
    r = subprocess.run(['git', '-C', '/tmp/repo', '-c', 'credential.helper=', '-c', 'user.name=MBSE CG Artist', '-c', 'user.email=cg@mbse.invalid'] + list(a), env=env, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(tok, '***'); return r.returncode, out
run('add', '-A'); print(run('commit', '-m', msg)[1][-120:]); print('pull', run('pull', '--rebase', '--autostash', 'https://github.com/Miomio989/ut-msp-game.git', 'main')[1][-300:])
rc, out = run('push', 'https://x-access-token:%s@github.com/Miomio989/ut-msp-game.git' % tok, 'HEAD:main'); print('push rc', rc, out[-300:]); os.unlink(ask.name)
