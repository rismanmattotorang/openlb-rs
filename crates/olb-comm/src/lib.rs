// SPDX-License-Identifier: GPL-3.0-or-later
//! Messages between the processes that share a lattice.
//!
//! All processes run the same program on the same case, so every one of them can work out what
//! the others need. A [`Communicator`] therefore only moves bytes: nobody asks for data.
//! As in MPI, a lost process ends the program.
#![forbid(unsafe_code)]

#[cfg(feature = "mpi")]
mod with_mpi;
#[cfg(feature = "mpi")]
pub use with_mpi::{Mpi, World};

use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, channel};

/// One of several equal processes.
pub trait Communicator: Send + Sync {
    /// Number of this process, from 0.
    fn rank(&self) -> usize;
    /// Number of processes.
    fn size(&self) -> usize;
    /// Send at most one message to every peer and receive the announced ones: pairs of rank
    /// and length in bytes. The result has the order of `from`. Every process must call this
    /// at the same point of the program.
    fn exchange(&self, send: Vec<(usize, Vec<u8>)>, from: &[(usize, usize)]) -> Vec<Vec<u8>>;
}

/// The only process.
#[derive(Clone, Copy, Debug, Default)]
pub struct Solo;

impl Communicator for Solo {
    fn rank(&self) -> usize {
        0
    }
    fn size(&self) -> usize {
        1
    }
    fn exchange(&self, _: Vec<(usize, Vec<u8>)>, from: &[(usize, usize)]) -> Vec<Vec<u8>> {
        vec![Vec::new(); from.len()]
    }
}

/// Threads of one program in the place of processes. With it, every test of the distributed
/// lattice runs without MPI.
pub struct Threads {
    rank: usize,
    to: Vec<Sender<Vec<u8>>>,
    from: Vec<Mutex<Receiver<Vec<u8>>>>,
}

impl Threads {
    /// One communicator for every thread.
    pub fn group(size: usize) -> Vec<Self> {
        let mut group: Vec<Self> = (0..size)
            .map(|rank| Self {
                rank,
                to: Vec::new(),
                from: Vec::new(),
            })
            .collect();
        for a in 0..size {
            for b in 0..size {
                let (to, from) = channel();
                group[a].to.push(to);
                group[b].from.push(Mutex::new(from));
            }
        }
        group
    }
}

impl Communicator for Threads {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.to.len()
    }
    fn exchange(&self, send: Vec<(usize, Vec<u8>)>, from: &[(usize, usize)]) -> Vec<Vec<u8>> {
        for (peer, message) in send {
            if self.to[peer].send(message).is_err() {
                panic!("thread {peer} is gone");
            }
        }
        let receive = |&(peer, len): &(usize, usize)| {
            let message = self.from[peer].lock().ok().and_then(|r| r.recv().ok());
            match message {
                Some(m) if m.len() == len => m,
                _ => panic!("no message, or another one than expected, from thread {peer}"),
            }
        };
        from.iter().map(receive).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everybody_gets_the_right_message() {
        std::thread::scope(|s| {
            for c in Threads::group(4) {
                s.spawn(move || {
                    let (me, n) = (c.rank(), c.size());
                    for round in 0..50 {
                        // to all others; the length depends on both ends
                        let text = |a: usize, b: usize| vec![(a * 10 + b + round) as u8; a + 2 * b];
                        let peers = || (0..n).filter(|&p| p != me);
                        let send = peers().map(|p| (p, text(me, p))).collect();
                        let from: Vec<_> = peers().map(|p| (p, p + 2 * me)).collect();
                        let got = c.exchange(send, &from);
                        for (p, m) in peers().zip(got) {
                            assert_eq!(m, text(p, me));
                        }
                    }
                });
            }
        });
    }
}
