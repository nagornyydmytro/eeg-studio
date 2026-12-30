; EEG Studio per-user installer (Inno Setup 7). Built by scripts/build_release.py, which passes AppVer, Stage, Out and Root.
; No administrator rights. Recordings live in %LOCALAPPDATA%\EEG-Studio\data and are never touched here.
; /ISOLATED=1 with /DIR=... is for tests: no registry entry, shortcuts go to <DIR>-shortcuts.
#define Name "EEG Studio"

[Setup]
AppId=EEGStudioPackaged
AppName={#Name}
AppVersion={#AppVer}
AppVerName={#Name} {#AppVer}
VersionInfoVersion={#NumVer}
DefaultDirName={localappdata}\Programs\{#Name}
DisableProgramGroupPage=yes
DisableDirPage=auto
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir={#Out}
OutputBaseFilename=EEG-Studio-{#AppVer}-Setup
SetupIconFile={#Root}\assets\eeg-studio.ico
UninstallDisplayIcon={app}\eeg-studio.ico
UninstallDisplayName={#Name}
CreateUninstallRegKey=not Isolated
UsePreviousAppDir=yes
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=no
ShowLanguageDialog=auto

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"

[CustomMessages]
en.Desktop=Create a desktop shortcut
ru.Desktop=Создать ярлык на рабочем столе
en.Stop=Stop EEG Studio
ru.Stop=Остановить EEG Studio
en.Previous=EEG Studio - previous version
ru.Previous=EEG Studio - прежняя версия
en.Data=EEG Studio recordings
ru.Data=Записи EEG Studio
en.Run=Open EEG Studio
ru.Run=Открыть EEG Studio
en.Checking=Checking the new version...
ru.Checking=Проверка новой версии...
en.Busy=EEG Studio is busy or is recording. Finish the recording and run the installer again. Nothing was changed.
ru.Busy=Студия занята или идёт запись. Завершите запись и запустите установщик снова. Ничего не изменено.
en.NoCopy=The backup of your recordings was not created. Continue without it? The installer does not change recordings.
ru.NoCopy=Копия записей не создана. Продолжить без неё? Установщик записи не меняет.
en.Bad=The new version did not pass its check, so it was not activated. The previous version, if there was one, still works.
ru.Bad=Новая версия не прошла проверку и не включена. Прежняя версия, если она была, продолжает работать.
en.Kept=EEG Studio was removed. Your recordings were kept in this folder:
ru.Kept=Программа удалена. Записи сохранены в папке:

[Tasks]
Name: "desktop"; Description: "{cm:Desktop}"; Check: DesktopFree

[InstallDelete]
Type: filesandordirs; Name: "{app}\versions\{#AppVer}"

[Files]
Source: "{#Stage}\version\*"; DestDir: "{app}\versions\{#AppVer}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Root}\scripts\packaged.py"; DestDir: "{app}"; DestName: "studio.pyw"; Flags: ignoreversion
Source: "{#Root}\assets\eeg-studio.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{code:Menu}\{#Name}"; Filename: "{app}\versions\{#AppVer}\python\pythonw.exe"; Parameters: """{app}\studio.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\eeg-studio.ico"
Name: "{code:Menu}\{cm:Stop}"; Filename: "{app}\versions\{#AppVer}\python\pythonw.exe"; Parameters: """{app}\studio.pyw"" --stop"; WorkingDir: "{app}"; IconFilename: "{app}\eeg-studio.ico"
Name: "{code:Menu}\{cm:Previous}"; Filename: "{app}\versions\{#AppVer}\python\pythonw.exe"; Parameters: """{app}\studio.pyw"" --previous"; WorkingDir: "{app}"; IconFilename: "{app}\eeg-studio.ico"
Name: "{code:Menu}\{cm:Data}"; Filename: "{code:DataDir}"; Check: not Isolated
Name: "{code:Desk}\{#Name}"; Filename: "{app}\versions\{#AppVer}\python\pythonw.exe"; Parameters: """{app}\studio.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\eeg-studio.ico"; Tasks: desktop

[Run]
Filename: "{app}\versions\{#AppVer}\python\pythonw.exe"; Parameters: """{app}\studio.pyw"""; Description: "{cm:Run}"; Flags: postinstall nowait skipifsilent; Check: Activated

[UninstallDelete]
Type: filesandordirs; Name: "{app}\versions"
Type: files; Name: "{app}\current.json"

[Code]
var
  Ok: Boolean;

function Isolated: Boolean;
begin
  Result := ExpandConstant('{param:ISOLATED|0}') = '1';
end;

function Activated: Boolean;
begin
  Result := Ok;
end;

function DataDir(P: String): String;
begin
  Result := GetEnv('EEG_STUDIO_DATA');
  if Result = '' then
    Result := ExpandConstant('{localappdata}\EEG-Studio\data');
end;

function Menu(P: String): String;
begin
  if Isolated then
    Result := ExpandConstant('{app}-shortcuts\menu')
  else
    Result := ExpandConstant('{userprograms}\{#Name}');
end;

function Desk(P: String): String;
begin
  if Isolated then
    Result := ExpandConstant('{app}-shortcuts\desktop')
  else
    Result := ExpandConstant('{userdesktop}');
end;

// An EEG Studio shortcut made by a repository install is left alone
function DesktopFree: Boolean;
begin
  Result := Isolated or not FileExists(ExpandConstant('{userdesktop}\{#Name}.lnk')) or RegKeyExists(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\EEGStudioPackaged_is1');
end;

// The interpreter of the version in use, read from current.json
function CurrentPython: String;
var
  S: AnsiString;
  T: String;
  I: Integer;
begin
  Result := '';
  if LoadStringFromFile(ExpandConstant('{app}\current.json'), S) then begin
    T := String(S);
    I := Pos('"current": "', T);
    if I > 0 then begin
      T := Copy(T, I + 12, Length(T));
      Result := ExpandConstant('{app}\versions\') + Copy(T, 1, Pos('"', T) - 1) + '\python\pythonw.exe';
      if not FileExists(Result) then
        Result := '';
    end;
  end;
end;

function Studio(Python, Args: String): Integer;
begin
  if not Exec(Python, '"' + ExpandConstant('{app}\studio.pyw') + '" ' + Args, ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Result) then
    Result := -1;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  R: Integer;
begin
  Result := '';
  if CurrentPython = '' then
    Exit;
  R := Studio(CurrentPython, '--before-update');
  if R = 3 then begin
    if SuppressibleMsgBox(CustomMessage('NoCopy'), mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) <> IDYES then
      Result := CustomMessage('NoCopy');
  end else if R <> 0 then
    Result := CustomMessage('Busy');
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    WizardForm.StatusLabel.Caption := CustomMessage('Checking');
    Ok := Studio(ExpandConstant('{app}\versions\{#AppVer}\python\pythonw.exe'), '--activate {#AppVer}') = 0;
    if not Ok then
      SuppressibleMsgBox(CustomMessage('Bad'), mbError, MB_OK, IDOK);
  end;
end;

function GetCustomSetupExitCode: Integer;
begin
  Result := 0;
  if not Ok then
    Result := 20;
end;

function InitializeUninstall: Boolean;
begin
  Result := True;
  if (CurrentPython <> '') and (Studio(CurrentPython, '--stop') <> 0) then begin
    SuppressibleMsgBox(CustomMessage('Busy'), mbError, MB_OK, IDOK);
    Result := False;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(DataDir('')) then
    SuppressibleMsgBox(CustomMessage('Kept') + #13#10#13#10 + DataDir(''), mbInformation, MB_OK, IDOK);
end;
