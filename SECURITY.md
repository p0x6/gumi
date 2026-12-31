# Security

## Report a problem

Please report privately, not in a public issue: on GitHub, open the **Security** tab and choose
**Report a vulnerability**. Say what you found, how to reproduce it, and what someone could do with it.
Do not include real prompts or other people's data.

This is a volunteer project. We aim to reply within a week and will credit you if you want.

Only the latest version is supported. Nothing here has had an independent security audit.

## Already known, not a vulnerability

- **A Mac that takes part can recover the prompts it helps answer.** The numbers passed between Macs can be
  turned back into text, and encryption between Macs does not change that.
- A participating Mac can return wrong results without being noticed.
- An invite works for whoever uses it first.
- The first Mac holds the network's master key.
- `--insecure` switches protection off. That is its purpose.

## We especially want to hear about

- Someone without an invite reading traffic or connecting.
- A removed Mac that can still take part.
- One conversation's content reaching another.
- Prompts, answers or token ids being written to disk.
- A prompt, or a model's answer, that makes any Mac do something other than show text.
- A member making another Mac run code, open files or connect to addresses it should not.
- The local control page or API being reachable from another machine or a website.

Full threat model: [join/THREAT_MODEL.md](join/THREAT_MODEL.md).
