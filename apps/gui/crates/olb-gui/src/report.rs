// SPDX-License-Identifier: GPL-3.0-or-later
//! The report of a run, with pictures of the middle plane.

use crate::store::Store;
use gpui_kit::{AppContext as _, Context, Task};
use olb_view::color::color_range;
use olb_view::report::{Figure, html};
use olb_view::{Grid, Map, Quantity, Slice};

fn figure(g: &Grid, q: Quantity) -> Option<Figure> {
    let s = q.of(g);
    // the plane normal to the shortest edge shows most
    let size = g.points.size;
    let axis = (0..3).rev().min_by_key(|&d| size[d])?;
    let slice = Slice::new(&s, axis, size[axis] / 2)?;
    let signed = q.is_signed();
    let map = if signed { Map::CoolWarm } else { Map::Viridis };
    let range = color_range(s.range, signed);
    let longest = slice.size[0].max(slice.size[1]).max(1);
    let image = slice.paint(map, range).enlarged(900usize.div_ceil(longest));
    let title = format!(
        "{} in the middle plane normal to {}, from {} to {} {}",
        q.name(),
        ["x", "y", "z"][axis],
        range[0],
        range[1],
        q.unit()
    );
    let png = image.png().ok()?;
    Some(Figure { title, png })
}

/// Write the report of a run and let the user save it.
pub fn save(store: &Store, id: u64, cx: &mut Context<Store>) -> Task<Result<u64, String>> {
    let Some(run) = store.run(id).cloned() else {
        return Task::ready(Err(format!("run {id} does not exist")));
    };
    let (grid, api) = (store.grid(id).cloned(), store.api().clone());
    let text = store.text_of(id, cx);
    cx.spawn(async move |_, cx| {
        let text = text.await?;
        let name = format!("run-{id}.html");
        let page = cx.background_spawn(async move {
            let all = [Quantity::Speed, Quantity::Pressure];
            let figures = grid.iter().flat_map(|g| all.map(|q| figure(g, q)));
            let figures: Vec<_> = figures.flatten().collect();
            html(&run, &text, &figures).into_bytes()
        });
        let page = page.await;
        let saved = cx.update(|cx| api.save(name, page, cx));
        saved.await.map(|_| id)
    })
}
