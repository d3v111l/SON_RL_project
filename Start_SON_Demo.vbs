' Запуск LTE SON Demo без консольного вікна (подвійний клік).

Option Explicit



Dim shell, fso, root, streamlitExe, cmd



Set shell = CreateObject("WScript.Shell")

Set fso = CreateObject("Scripting.FileSystemObject")

root = fso.GetParentFolderName(WScript.ScriptFullName)

streamlitExe = root & "\.venv\Scripts\streamlit.exe"



If Not fso.FileExists(streamlitExe) Then

    MsgBox "Не знайдено .venv." & vbCrLf & vbCrLf & _

           "Створіть середовище:" & vbCrLf & _

           "  python -m venv .venv" & vbCrLf & _

           "  .venv\Scripts\pip install -r requirements.txt", _

           vbCritical, "LTE SON Demo"

    WScript.Quit 1

End If



shell.CurrentDirectory = root

shell.Run "cmd /c start """" http://localhost:8501", 0, False

WScript.Sleep 1500



cmd = """" & streamlitExe & """ run """ & root & "\streamlit_app.py"" --server.headless true"

shell.Run cmd, 0, False


