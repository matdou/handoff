# Columbia VPN

Insomnia is only reachable over the Cisco VPN (`vpn.columbia.edu`).

- Check it: `/opt/cisco/secureclient/bin/vpn state`.
- Connect: `vpnon`. The user approves a Duo push. Disconnect: `vpnoff`.
- If ssh times out, the VPN has dropped. Reconnect.

macOS zsh example (password in the Keychain):
```zsh
vpnon() { printf '<uni>\n%s\npush\ny\n' "$(security find-generic-password -a <uni> -s columbia-vpn -w)" | /opt/cisco/secureclient/bin/vpn -s connect vpn.columbia.edu; }
alias vpnoff='/opt/cisco/secureclient/bin/vpn disconnect'
```
