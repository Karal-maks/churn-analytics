New-Item -ItemType Directory -Force -Path data | Out-Null
Invoke-WebRequest "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip" -OutFile data/online_retail_ii.zip
Expand-Archive data/online_retail_ii.zip -DestinationPath data -Force
Get-ChildItem data | Select-Object Name, Length