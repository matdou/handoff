# Columbia VPN

Insomnia is only reachable over the Columbia VPN (Cisco Secure Client, `vpn.columbia.edu`). Each connection sends a Duo push to your phone.

To check whether you're connected:
```bash
/opt/cisco/secureclient/bin/vpn state
```
If `ssh` hangs or times out, the VPN has probably dropped. Reconnect.

## Optional: connect from the terminal (macOS, zsh)

Store your password in the Keychain once (it prompts for it):
```bash
security add-generic-password -a <uni> -s columbia-vpn -w
```
Add to `~/.zshrc`:
```zsh
vpnon() { printf '<uni>\n%s\npush\ny\n' "$(security find-generic-password -a <uni> -s columbia-vpn -w)" | /opt/cisco/secureclient/bin/vpn -s connect vpn.columbia.edu; }
alias vpnoff='/opt/cisco/secureclient/bin/vpn disconnect'
```
Then `vpnon` connects (approve the Duo push) and `vpnoff` disconnects. On other systems, the Cisco app works the same way.
