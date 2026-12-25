//! The command line of the file tools: option values, `--help` and the exit status.

use std::env::ArgsOs;
use std::ffi::OsString;
use std::fmt::Display;
use std::io::{ErrorKind, Write};
use std::ops::RangeInclusive;
use std::process::ExitCode;
use std::str::FromStr;

/// The argument after the option `name`.
///
/// # Errors
/// When the command line ends there.
pub fn value(args: &mut impl Iterator<Item = OsString>, name: &str) -> Result<OsString, String> {
    args.next().ok_or_else(|| format!("{name} needs a value"))
}

/// The number after the option `name`.
///
/// # Errors
/// When there is none or it lies outside `range`.
pub fn number<T: FromStr + PartialOrd + Display>(
    args: &mut impl Iterator<Item = OsString>,
    name: &str,
    range: RangeInclusive<T>,
) -> Result<T, String> {
    let value = value(args, name)?;
    value
        .to_str()
        .and_then(|v| v.parse().ok())
        .filter(|v| range.contains(v))
        .ok_or_else(|| {
            let (start, end) = range.into_inner();
            format!("{name} must be {start} to {end}, not {value:?}")
        })
}

/// Writes `text` and a line end to stdout. A reader that left early, as `head`
/// does, is no error.
///
/// # Errors
/// When stdout takes no more for another reason, such as a full disk.
pub fn print_line(text: &str) -> Result<(), String> {
    let mut stdout = std::io::stdout().lock();
    match writeln!(stdout, "{text}").and_then(|()| stdout.flush()) {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => Err(format!("stdout: {e}")),
        _ => Ok(()),
    }
}

/// Runs `tool` on this process's arguments: `parse` gives the options, `None` for
/// `--help`, or what is wrong with them. The status is 0 after `work` or the help,
/// 1 when either fails and 2 for a usage error.
pub fn run<O>(
    tool: &str,
    usage: &str,
    parse: impl FnOnce(&mut std::iter::Skip<ArgsOs>) -> Result<Option<O>, String>,
    work: impl FnOnce(O) -> Result<(), String>,
) -> ExitCode {
    let done = match parse(&mut std::env::args_os().skip(1)) {
        Ok(Some(options)) => work(options),
        Ok(None) => print_line(usage),
        Err(message) => {
            eprintln!("{tool}: {message}\nTry '{tool} --help'.");
            return ExitCode::from(2);
        }
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{tool}: {message}");
            ExitCode::FAILURE
        }
    }
}
