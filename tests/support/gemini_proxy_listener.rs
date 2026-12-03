use std::{
    io,
    net::{Ipv4Addr, SocketAddr},
    path::Path,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use tokio::{
    net::TcpStream,
    process::Child,
    time::{sleep, timeout},
};

/// Wait for a proxy started with `--port 0` to announce and accept connections at its own address.
pub(super) async fn wait_for_listener(
    child: &mut Child,
    log: &Path,
    stderr: &Path,
    limit: Duration,
) -> Result<SocketAddr> {
    timeout(limit, async {
        let mut address = None;
        loop {
            if let Some(status) = child.try_wait()? {
                bail!("proxy exited with {status}; see {}", stderr.display());
            }
            if address.is_none() {
                match tokio::fs::read_to_string(log).await {
                    Ok(records) => {
                        // The logger appends a newline after the complete JSON record.
                        for line in records
                            .split_inclusive('\n')
                            .filter(|line| line.ends_with('\n'))
                        {
                            let record: Value = serde_json::from_str(line)?;
                            if record["service"] != "server" || record["msg"] != "server listening"
                            {
                                continue;
                            }
                            let fields = &record["fields"];
                            ensure!(
                                fields["bindAddress"] == Ipv4Addr::LOCALHOST.to_string(),
                                "proxy reported a non-loopback listener"
                            );
                            let port = fields["port"]
                                .as_u64()
                                .and_then(|port| u16::try_from(port).ok())
                                .filter(|&port| port != 0)
                                .context("proxy did not report a bound port")?;
                            address = Some(SocketAddr::from((Ipv4Addr::LOCALHOST, port)));
                            break;
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => {
                        return Err(error).with_context(|| format!("read {}", log.display()));
                    }
                }
            }
            if let Some(address) = address
                && TcpStream::connect(address).await.is_ok()
                && child.try_wait()?.is_none()
            {
                return Ok(address);
            }
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| {
        format!(
            "proxy did not listen; see {} and {}",
            log.display(),
            stderr.display()
        )
    })?
}
