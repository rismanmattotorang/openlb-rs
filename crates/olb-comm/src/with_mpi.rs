// SPDX-License-Identifier: GPL-3.0-or-later
//! Processes that were started by `mpirun`.

use crate::Communicator;
use mpi::Threading;
use mpi::environment::Universe;
use mpi::point_to_point::{Destination, Source};
use mpi::request::WaitGuard;
use mpi::topology::{Communicator as _, SimpleCommunicator};

/// MPI counts the bytes of a message with 32 bits, so longer ones go in pieces. Messages
/// between two processes keep their order.
const PIECE: usize = 1 << 30;

/// Keeps MPI alive. It ends when this value is dropped; after a panic all processes end, as
/// with [`Mpi::abort`].
pub struct World {
    _universe: Universe,
}

impl Drop for World {
    fn drop(&mut self) {
        if std::thread::panicking() {
            SimpleCommunicator::world().abort(1)
        }
    }
}

/// The communicator of all processes, `MPI_COMM_WORLD`.
#[derive(Clone, Copy, Debug)]
pub struct Mpi {
    rank: usize,
    size: usize,
}

/// Parts of at most `n` bytes; an empty message is one empty part.
fn pieces(b: &[u8], n: usize) -> impl Iterator<Item = &[u8]> {
    let first = b.len().min(n);
    std::iter::once(&b[..first]).chain(b[first..].chunks(n))
}
fn pieces_mut(b: &mut [u8], n: usize) -> impl Iterator<Item = &mut [u8]> {
    let first = b.len().min(n);
    let (first, rest) = b.split_at_mut(first);
    std::iter::once(first).chain(rest.chunks_mut(n))
}

impl World {
    /// Start MPI. `None` if it runs already, or if it does not let the main thread talk
    /// while others compute.
    pub fn start() -> Option<(Self, Mpi)> {
        let (universe, threads) = mpi::initialize_with_threading(Threading::Serialized)?;
        if threads < Threading::Serialized {
            return None;
        }
        let world = universe.world();
        let mpi = Mpi {
            rank: world.rank() as usize,
            size: world.size() as usize,
        };
        let world = Self {
            _universe: universe,
        };
        Some((world, mpi))
    }
}

impl Mpi {
    /// End all processes. One that stops alone would leave the others waiting for its
    /// messages.
    pub fn abort(&self, code: i32) -> ! {
        SimpleCommunicator::world().abort(code)
    }
}

impl Communicator for Mpi {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.size
    }
    fn exchange(&self, send: Vec<(usize, Vec<u8>)>, from: &[(usize, usize)]) -> Vec<Vec<u8>> {
        let world = SimpleCommunicator::world();
        let mut got: Vec<Vec<u8>> = from.iter().map(|&(_, len)| vec![0; len]).collect();
        mpi::request::scope(|scope| {
            // receivers first, so that large messages need no copy on arrival
            let mut open = Vec::new();
            for (&(peer, _), buffer) in from.iter().zip(&mut got) {
                let peer = world.process_at_rank(peer as i32);
                for piece in pieces_mut(buffer, PIECE) {
                    let request = peer.immediate_receive_into(scope, piece);
                    open.push(WaitGuard::from(request));
                }
            }
            for (peer, message) in &send {
                let peer = world.process_at_rank(*peer as i32);
                for piece in pieces(message, PIECE) {
                    open.push(WaitGuard::from(peer.immediate_send(scope, piece)));
                }
            }
        });
        got
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_ends_cut_a_message_in_the_same_way() {
        for len in [0, 1, 4, 5, 8, 9] {
            let mut b: Vec<u8> = (0..len).collect();
            let sent: Vec<Vec<u8>> = pieces(&b, 4).map(<[u8]>::to_vec).collect();
            let received: Vec<Vec<u8>> = pieces_mut(&mut b, 4).map(|p| p.to_vec()).collect();
            assert_eq!(sent, received);
            assert_eq!(sent.concat(), b);
            assert!(sent.iter().all(|p| p.len() <= 4));
        }
    }
}
