import sys, io, types, contextlib,tempfile
from unittest.mock import patch
import common
class Launcher:
    def __init__(self,args):
        self.app=self
    @staticmethod
    def add_app_launcher_args(parser):pass
    def close(self):
        calls.append("close")
        if fail:
            assert "RuntimeError: scene test" in errors.getvalue()
            assert errors.flushed
class Stream(io.StringIO):
    flushed=False
    def flush(self):
        self.flushed=True
sys.modules["isaaclab.app"]=types.SimpleNamespace(AppLauncher=Launcher)
with tempfile.NamedTemporaryFile() as f:
    for mode in ("train","check","play"):
        for fail in (False,True):
            sys.argv=["test","--task","G1-Blind-Velocity-v0"]+(["--checkpoint",f.name] if mode=="play" else [])
            calls=[]
            errors=Stream()
            with contextlib.redirect_stderr(errors),patch.object(common,"run",side_effect=RuntimeError("scene test") if fail else None):
                try:common.main(mode)
                except SystemExit as e:
                    assert fail and e.code==1 and isinstance(e.__cause__,RuntimeError)
                    assert mode.upper()+" ERROR" in errors.getvalue()
                else:assert not fail and not errors.getvalue()
            assert calls==["close"]
            print(mode,fail,"PASS")
