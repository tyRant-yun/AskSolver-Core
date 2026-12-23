use riverline_river_cpu::{
    cards::combo,
    ir::{Rules, Tree},
    Solver,
};
fn main() -> Result<(), String> {
    let rules = Rules {
        pot: 100,
        stacks: [200, 300],
        minimum: 10,
        raise_cap: 1,
        bets: [vec![5000, 10000], vec![5000, 10000]],
        raises: [vec![5000, 10000], vec![5000, 10000]],
    };
    let mut solver = Solver::new(
        Tree::build(&rules)?,
        [0, 5, 10, 19, 28],
        [
            vec![(combo("AcAd")?, 1.), (combo("7c8c")?, 1.)],
            vec![(combo("KcKd")?, 1.), (combo("JhJd")?, 2.)],
        ],
    )?;
    solver.train(20000);
    let q = solver.query(&[], combo("AcAd")?)?;
    println!(
        "root EV {:?}, BR {:?}, exploitability {:.6} centibb",
        solver.values(false),
        solver.values(true),
        solver.exploitability()
    );
    println!(
        "root AcAd actions {:?}, average {:?}, EV {:?}, joint path mass {}, node mass {}",
        q.actions, q.strategy, q.action_ev, q.combo_path_mass, q.node_path_mass
    );
    Ok(())
}
