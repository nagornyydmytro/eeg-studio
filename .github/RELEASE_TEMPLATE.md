# EEG Studio {version}

A research and learning tool, not a medical device. Mental control is not confirmed.

## What is new

<!-- From CHANGELOG.md. Only features that are merged and tested. -->

## Install

1. Download `EEG-Studio-{version}-Setup.exe`. Windows 11 with Chrome or Edge is needed.
2. Compare the checksum: `Get-FileHash .\EEG-Studio-{version}-Setup.exe`

   ```text
   {sha256}
   ```

3. The installer has no publisher signature, so Windows may show a SmartScreen warning. A matching checksum only shows that your file is the one listed on the release page. It is not a signature and not a safety check. Do not bypass the warning on the strength of the checksum alone. Continue (**More info**, **Run anyway**) only if you took the file from the project's own release page and you choose to trust its author. Otherwise, or if your organisation forbids unsigned software, do not run it; install from source.

Updating keeps your recordings and the previous version. To go back, use **EEG Studio - previous version** in the Start menu.

## Tested

<!-- What was run, on what, with which result. List what was not tested. -->

## Known limits

Hardware acceptance is not finished. No effect on a person is confirmed. See docs/LIMITATIONS.md.

Built from commit {commit}.
