# VPN access

The cluster is only reachable over the Columbia VPN (`vpn.columbia.edu`, Cisco Secure Client). The CLI can be scripted so connecting is one command.

Example with zsh on macOS (password in the Keychain, Duo push as second factor):
```zsh
vpnon() {
  printf '<uni>\n%s\npush\ny\n' "$(security find-generic-password -a <uni> -s columbia-vpn -w)" \
    | /opt/cisco/secureclient/bin/vpn -s connect vpn.columbia.edu
}
alias vpnoff='/opt/cisco/secureclient/bin/vpn disconnect'
```
On other OSes, do the same with that system's secret store and Cisco CLI path.

- Check: `/opt/cisco/secureclient/bin/vpn state`
- If `ssh` times out, the VPN has probably dropped. Reconnect.
