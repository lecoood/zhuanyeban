"""GUI entry point. Report even a Qt/import failure to the user in windowed builds."""
from pathlib import Path
import ctypes
import os
import sys
import traceback
from datetime import datetime

if __name__ == '__main__':
    base = Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent
    try:
        if os.name=='nt':
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('CaseStudio.Pro.2')
        import studio
        sys.excepthook=studio.hook
        code=studio.main()
    except Exception as exc:
        detail=traceback.format_exc()
        log=base/'运行日志.txt'
        try:
            with log.open('a',encoding='utf8') as f:
                f.write(f'\n{datetime.now()}\n{detail}')
            hint='详细信息已保存到 '+str(log)
        except OSError:
            hint='请检查程序目录的读写权限。'
        if '--self-test' in sys.argv or os.name!='nt':
            if sys.stderr:print(detail,file=sys.stderr)
        else:
            ctypes.windll.user32.MessageBoxW(0, str(exc)+'\n'+hint,'手机壳模板制作器专业版 · 启动失败',16)
        code=1
    sys.exit(code)
