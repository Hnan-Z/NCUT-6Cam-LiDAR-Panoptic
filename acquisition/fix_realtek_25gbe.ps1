# -*- coding: utf-8 -*-
# Realtek Gaming 2.5GbE (RTL8125BG) 掉卡修复 / 驱动退回 / 重装 / 采集网口一键配置工具
# 适用于: MECHREVO 耀世系列 (PCI\VEN_10EC&DEV_8125&SUBSYS_70131D05&REV_05)

$ErrorActionPreference = "Continue"

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-Admin)) {
    Write-Host "[提示] 正在请求管理员权限..." -ForegroundColor Yellow
    Start-Process powershell -Verb RunAs -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit 0
}

$ParentRootPort = "PCI\VEN_8086&DEV_7F3E&SUBSYS_00000000&REV_10\3&36CB97A3&0&E6"
$RealtekInstId  = "PCI\VEN_10EC&DEV_8125&SUBSYS_70131D05&REV_05\01000000684CE00000"
$LocalInfPath   = "C:\Program Files (x86)\Realtek\NICDRV_8169\WIN10\rt640x64.inf"
$LocalInstaller = "C:\Program Files (x86)\Realtek\NICDRV_8169\RTINSTALLER64.EXE"

function Show-Status {
    Write-Host "`n================ 当前有线网卡状态 ================" -ForegroundColor Cyan
    $nic = Get-PnpDevice -Class Net -ErrorAction SilentlyContinue | Where-Object {
        $_.FriendlyName -match "Realtek.*2\.5GbE|Realtek.*GbE|Ethernet|以太网|RTL815|ASIX"
    }
    if ($nic) {
        $nic | Format-Table Status, ConfigManagerErrorCode, FriendlyName, InstanceId -AutoSize
    } else {
        Write-Host "未找到任何有线网卡记录。" -ForegroundColor Red
    }

    $active = Get-NetAdapter -ErrorAction SilentlyContinue | Where-Object {
        $_.InterfaceDescription -match "Realtek.*2\.5GbE|Realtek.*GbE|Ethernet|RTL815|ASIX"
    }
    if ($active) {
        Write-Host "[成功] 检测到在线有线网卡:" -ForegroundColor Green
        $active | Format-Table Name, InterfaceDescription, Status, LinkSpeed, DriverVersion -AutoSize
    } else {
        Write-Host "[当前离线] Windows 尚未在 PCIe/USB 总线上检测到活跃有线网卡。" -ForegroundColor Yellow
    }

    $children = Get-PnpDeviceProperty -InstanceId $ParentRootPort -KeyName "DEVPKEY_Device_Children" -ErrorAction SilentlyContinue
    $childVal = if ($children -and $children.Data) { ($children.Data -join ", ") } else { "(空 - 芯片未响应 PCIe 枚举)" }
    Write-Host "父级 PCIe 根端口 (7F3E) 下挂设备: $childVal"
    Write-Host "==================================================`n" -ForegroundColor Cyan
}

function Disable-FastStartupAndNicPowerSave {
    Write-Host "[1/2] 关闭 Windows 快速启动 (HiberbootEnabled = 0)..." -ForegroundColor Cyan
    try {
        Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Power" -Name "HiberbootEnabled" -Value 0 -Type DWord -Force
        Write-Host "  已关闭 Windows 快速启动。" -ForegroundColor Green
    } catch {
        Write-Host "  关闭快速启动失败: $_" -ForegroundColor Red
    }

    Write-Host "[2/2] 禁用 Realtek 2.5GbE 注册表节能项 (防 Deep Sleep 再次掉卡)..." -ForegroundColor Cyan
    $netClass = "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e972-e325-11ce-bfc1-08002be10318}"
    Get-ChildItem $netClass -ErrorAction SilentlyContinue | ForEach-Object {
        $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
        if ($p -and $p.DriverDesc -match "Realtek.*2\.5GbE|Realtek.*GbE") {
            Write-Host "  正在修改注册表项: $($_.PSChildName) ($($p.DriverDesc))"
            Set-ItemProperty -Path $_.PSPath -Name "PowerSavingMode" -Value "0" -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $_.PSPath -Name "EnableGreenEthernet" -Value "0" -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $_.PSPath -Name "GigaLite" -Value "0" -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $_.PSPath -Name "*EEE" -Value "0" -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $_.PSPath -Name "PnPCapabilities" -Value 24 -Type DWord -ErrorAction SilentlyContinue
            Write-Host "  已禁用节能 / 绿色以太网 / EEE / 系统自动关闭设备。" -ForegroundColor Green
        }
    }
}

function Try-WakePciRootPort {
    Disable-FastStartupAndNicPowerSave
    Write-Host "`n[PCIe 唤醒] 检查父级根端口 $ParentRootPort ..." -ForegroundColor Cyan
    $port = Get-PnpDevice -InstanceId $ParentRootPort -ErrorAction SilentlyContinue
    if ($port) {
        $children = (Get-PnpDeviceProperty -InstanceId $ParentRootPort -KeyName "DEVPKEY_Device_Children" -ErrorAction SilentlyContinue).Data
        if (-not $children) {
            Write-Host "  根端口下当前无其他设备，正在重置该 PCIe 根端口..." -ForegroundColor Yellow
            Disable-PnpDevice -InstanceId $ParentRootPort -Confirm:$false -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 2
            Enable-PnpDevice -InstanceId $ParentRootPort -Confirm:$false -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 2
        } else {
            Write-Host "  根端口下已有设备 ($($children -join ', '))，跳过禁用仅执行扫描。"
        }
    }
    Write-Host "  正在执行 pnputil /scan-devices 重扫硬件总线..." -ForegroundColor Cyan
    pnputil /scan-devices
    Start-Sleep -Seconds 2
    Show-Status
}

function Rollback-ToInboxDriver {
    Write-Host "`n[驱动退回] 正在卸载第三方 Realtek 驱动 (oem63.inf / 10.72.524.2024)..." -ForegroundColor Yellow
    $drivers = pnputil /enum-drivers
    $oemToRemove = @()
    $curPub = ""
    foreach ($line in $drivers) {
        if ($line -match "Published Name:\s*(oem\d+\.inf)") { $curPub = $Matches[1] }
        if ($line -match "Original Name:\s*rt640x64\.inf") {
            if ($curPub) { $oemToRemove += $curPub }
        }
    }
    if ($oemToRemove.Count -eq 0) {
        Write-Host "  未找到第三方 rt640x64.inf 驱动包（可能已退回）。"
    } else {
        foreach ($oem in ($oemToRemove | Select-Object -Unique)) {
            Write-Host "  卸载驱动包: $oem ..."
            pnputil /delete-driver $oem /uninstall /force
        }
    }
    Write-Host "  移除幽灵网卡节点并重扫硬件..."
    pnputil /remove-device $RealtekInstId 2>$null
    Start-Sleep -Seconds 1
    pnputil /scan-devices
    Start-Sleep -Seconds 2
    Show-Status
    Write-Host "[说明] 如果网卡此时仍未出现，请先执行选项 [4] 彻底冷关机并拔电长按电源键 25 秒做 EC 复位，开机后系统会自动装上 Windows 原生驱动。" -ForegroundColor Cyan
}

function Reinstall-LocalRealtekDriver {
    Disable-FastStartupAndNicPowerSave
    Write-Host "`n[驱动重装] 正在使用本机官方驱动重新安装..." -ForegroundColor Cyan
    if (Test-Path $LocalInfPath) {
        Write-Host "  安装 INF: $LocalInfPath"
        pnputil /add-driver $LocalInfPath /install
    }
    if (Test-Path $LocalInstaller) {
        Write-Host "  是否同时启动 Realtek 官方安装程序 RTINSTALLER64.EXE? (Y/N)"
        $ans = Read-Host
        if ($ans -match "^[Yy]") {
            Start-Process -FilePath $LocalInstaller -Wait
        }
    } else {
        Write-Host "  未找到 $LocalInstaller" -ForegroundColor Red
    }
    pnputil /scan-devices
    Start-Sleep -Seconds 2
    Show-Status
}

function Configure-AcquisitionNetwork {
    Write-Host "`n[采集网口配置] 查找在线有线网卡..." -ForegroundColor Cyan
    $nic = Get-NetAdapter | Where-Object {
        $_.InterfaceDescription -match "Realtek.*2\.5GbE|Realtek.*GbE|Ethernet|RTL815|ASIX|USB.*LAN"
    } | Select-Object -First 1
    if (-not $nic) {
        Write-Host "  未检测到在线的有线网卡，请先确保网卡恢复在线后再运行此项！" -ForegroundColor Red
        return
    }
    Write-Host "  目标网卡: $($nic.Name) ($($nic.InterfaceDescription))" -ForegroundColor Green

    # 关闭高级属性节能并尽量开启巨型帧 (有利于 6 路海康 GigE 相机)
    Set-NetAdapterAdvancedProperty -Name $nic.Name -RegistryKeyword "*EEE" -RegistryValue 0 -ErrorAction SilentlyContinue
    Set-NetAdapterAdvancedProperty -Name $nic.Name -RegistryKeyword "PowerSavingMode" -RegistryValue 0 -ErrorAction SilentlyContinue
    Set-NetAdapterAdvancedProperty -Name $nic.Name -RegistryKeyword "EnableGreenEthernet" -RegistryValue 0 -ErrorAction SilentlyContinue
    Set-NetAdapterAdvancedProperty -Name $nic.Name -RegistryKeyword "GigaLite" -RegistryValue 0 -ErrorAction SilentlyContinue

    # 配置静态 IP 192.168.0.100/24
    Write-Host "  正在设置静态 IP: 192.168.0.100 / 255.255.255.0 ..."
    Get-NetIPAddress -InterfaceIndex $nic.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
    New-NetIPAddress -InterfaceIndex $nic.ifIndex -IPAddress "192.168.0.100" -PrefixLength 24 -ErrorAction SilentlyContinue | Out-Null

    # 放行防火墙 UDP 2368 / 8308 (Velodyne) 和 3956 (GigE Vision)
    Write-Host "  正在添加 Windows 防火墙入站放行规则 (Velodyne UDP 2368/8308 & GigE Vision)..."
    New-NetFirewallRule -DisplayName "Velodyne HDL-32E Data (UDP 2368)" -Direction Inbound -Protocol UDP -LocalPort 2368 -Action Allow -ErrorAction SilentlyContinue | Out-Null
    New-NetFirewallRule -DisplayName "Velodyne HDL-32E Pos (UDP 8308)" -Direction Inbound -Protocol UDP -LocalPort 8308 -Action Allow -ErrorAction SilentlyContinue | Out-Null
    New-NetFirewallRule -DisplayName "Hikrobot GigE Vision (UDP 3956)" -Direction Inbound -Protocol UDP -LocalPort 3956 -Action Allow -ErrorAction SilentlyContinue | Out-Null

    Write-Host "  [完成] 有线网卡已配置为 192.168.0.100/24，可立即运行 run_diag.bat 或 run_gui.bat！" -ForegroundColor Green
}

while ($true) {
    Show-Status
    Write-Host "请选择要执行的操作:" -ForegroundColor White
    Write-Host "  [1] 关闭快速启动 + 禁用网卡节能 + 重置父级 PCIe 根端口 (尝试免重启唤醒)"
    Write-Host "  [2] 退回驱动: 卸载当前 Realtek 10.72 驱动 (oem63.inf) 并改用 Windows 原生驱动"
    Write-Host "  [3] 重装驱动: 使用本机 Realtek 官方包 (NICDRV_8169) 重新安装"
    Write-Host "  [4] 彻底冷关机 (先关快速启动与节能，随后立刻关机以便拔电长按电源键 25 秒做 EC 复位)"
    Write-Host "  [5] 网卡恢复后一键配置采集网络 (IP=192.168.0.100/24 + 防火墙放行 UDP 2368/8308)"
    Write-Host "  [0] 退出"
    $choice = Read-Host "`n输入编号"

    switch ($choice) {
        "1" { Try-WakePciRootPort; Pause }
        "2" { Rollback-ToInboxDriver; Pause }
        "3" { Reinstall-LocalRealtekDriver; Pause }
        "4" {
            Disable-FastStartupAndNicPowerSave
            Write-Host "`n[重要步骤] 电脑将在 5 秒后彻底关机，关机后请务必:" -ForegroundColor Yellow
            Write-Host "  1. 拔掉电源适配器（以及所有无关 USB）；"
            Write-Host "  2. 确保网线插在已通电的交换机/设备上；"
            Write-Host "  3. 长按笔记本电源键 25~30 秒释放主板残电（EC 硬复位）；"
            Write-Host "  4. 等待 10 秒后插上电源开机。"
            shutdown /s /t 5
            break
        }
        "5" { Configure-AcquisitionNetwork; Pause }
        "0" { break }
        default { Write-Host "无效选项。" -ForegroundColor Red }
    }
    if ($choice -eq "0" -or $choice -eq "4") { break }
}
