# Security policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.2.x   | Yes       |
| 0.1.x   | No        |

Fixes go into the latest 0.2.x release.

## What Fourier Samples does

Fourier Samples is a command-line tool that runs on your own machine. It runs no server, opens
no listening port and sends no telemetry. It reads your sample library and writes only:

- its own folders: its home (`~/.fourier` by default, with its logs), its
  config (`~/.config/fourier`), and the master, renders and releases;
- the CLAP model in the Hugging Face cache (`~/.cache/huggingface`);
- the device card you name to `fourier sync`;
- scratch folders in the system's temp folder, removed when the command ends.

It uses the network only for:

- `fourier setup` installing PyTorch and Transformers when you say yes (from PyPI, or PyTorch's
  own index for a CPU-only build);
- `fourier setup` downloading the CLAP model from Hugging Face once, pinned to one revision,
  when you say yes (nothing else downloads it).

Issues worth reporting privately include:

- a way for a crafted audio file, config file or device profile to run code,
  read or write outside the folders above, or delete or change files in a library;
- a path a build, render, publish or sync would write that escapes its target folder.

## Reporting a vulnerability

Please report it privately through GitHub: on the repository's **Security** tab, choose
**Report a vulnerability** (a private security advisory). Don't open a public issue for it.
Include the version (`fourier --version`), your OS and Python version, and the steps or files
that show the problem.

You can expect an acknowledgment within a week. We'll work on a fix in the private advisory,
credit you in the release notes unless you'd rather not be named, and publish the advisory when
a fixed release is out.
