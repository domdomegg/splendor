//! Game state and rules engine.
//!
//! All randomness happens at setup (deck shuffling from a seed); every
//! transition afterwards is deterministic, so a `(seed, action list)` pair
//! fully determines a game and states serialize without carrying an RNG.

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::data::{Card, Noble, CARDS, NOBLES};

pub type CardId = u8;
pub type NobleId = u8;

/// Gem/bonus colors, in the fixed index order used by every `[u8; 5]` array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Color {
    White = 0,
    Blue = 1,
    Green = 2,
    Red = 3,
    Black = 4,
}

impl Color {
    pub const ALL: [Color; 5] = [
        Color::White,
        Color::Blue,
        Color::Green,
        Color::Red,
        Color::Black,
    ];

    pub fn idx(self) -> usize {
        self as usize
    }
}

/// Index of gold (joker) tokens in `[u8; 6]` token arrays; 0..5 are `Color` indices.
pub const GOLD: usize = 5;

pub const WINNING_POINTS: u8 = 15;
pub const MAX_TOKENS_HELD: u8 = 10;
pub const MAX_RESERVED: usize = 3;
pub const DISPLAY_SLOTS: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Player {
    /// Held tokens by color, `tokens[GOLD]` for gold.
    pub tokens: [u8; 6],
    /// Discounts from owned cards, by color. Redundant with `owned` but kept
    /// in sync because it is read on every affordability check.
    pub bonuses: [u8; 5],
    /// Prestige points from owned cards and noble visits.
    pub points: u8,
    pub reserved: Vec<CardId>,
    pub owned: Vec<CardId>,
    pub nobles: Vec<NobleId>,
}

impl Player {
    fn new() -> Self {
        Player {
            tokens: [0; 6],
            bonuses: [0; 5],
            points: 0,
            reserved: Vec::new(),
            owned: Vec::new(),
            nobles: Vec::new(),
        }
    }

    pub fn token_count(&self) -> u8 {
        self.tokens.iter().sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    /// Current player must pick one of the four main actions (or pass if none).
    Play,
    /// Current player exceeded the 10-token limit and must discard one token
    /// at a time until back at the limit.
    Discard,
    /// Current player qualifies for more than one noble and must pick one.
    ChooseNoble,
    GameOver,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    /// Take 1-3 distinct colors. Taking fewer than 3 while more are available
    /// is allowed (it is almost always dominated, but keeps the rules
    /// permissive rather than strict).
    TakeDistinct(Vec<Color>),
    /// Take 2 of one color; only legal while the bank holds at least 4 of it.
    TakeSame(Color),
    ReserveDisplay {
        tier: u8,
        slot: u8,
    },
    ReserveDeck {
        tier: u8,
    },
    BuyDisplay {
        tier: u8,
        slot: u8,
    },
    BuyReserved {
        idx: u8,
    },
    /// Discard one token (color index, or `GOLD`) during the Discard phase.
    Discard(u8),
    ChooseNoble(NobleId),
    /// Only legal when no other action is: forfeit the turn.
    Pass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleError {
    WrongPhase,
    GameIsOver,
    EmptyBankPile,
    NotDistinctColors,
    TooManyColors,
    NeedFourInBankToTakeTwo,
    NoSuchCard,
    ReserveLimitReached,
    CannotAfford,
    NothingToDiscard,
    NobleNotEarned,
    OtherActionsAvailable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameState {
    pub players: Vec<Player>,
    /// Bank tokens by color, `bank[GOLD]` for gold.
    pub bank: [u8; 6],
    /// Face-down draw piles per tier (index 0 = tier 1); top card is `last()`.
    pub decks: [Vec<CardId>; 3],
    /// Face-up card display, `display[tier][slot]`; `None` once a tier's deck
    /// and slot are both exhausted.
    pub display: [[Option<CardId>; DISPLAY_SLOTS]; 3],
    /// Noble tiles still available.
    pub nobles: Vec<NobleId>,
    pub current: usize,
    pub phase: Phase,
    /// Completed rounds (increments when play wraps back to player 0).
    pub round: u32,
}

pub fn card(id: CardId) -> &'static Card {
    &CARDS[id as usize]
}

pub fn noble(id: NobleId) -> &'static Noble {
    &NOBLES[id as usize]
}

impl GameState {
    /// Set up a game for 2-4 players. All shuffling derives from `seed`.
    pub fn new(n_players: usize, seed: u64) -> Self {
        assert!((2..=4).contains(&n_players), "Splendor is for 2-4 players");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let gems_per_color: u8 = match n_players {
            2 => 4,
            3 => 5,
            _ => 7,
        };
        let mut bank = [gems_per_color; 6];
        bank[GOLD] = 5;

        let mut decks: [Vec<CardId>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for id in 0..CARDS.len() {
            decks[(CARDS[id].tier - 1) as usize].push(id as CardId);
        }
        for deck in decks.iter_mut() {
            deck.shuffle(&mut rng);
        }

        let mut display = [[None; DISPLAY_SLOTS]; 3];
        for (tier, deck) in decks.iter_mut().enumerate() {
            for slot in 0..DISPLAY_SLOTS {
                display[tier][slot] = deck.pop();
            }
        }

        let mut noble_ids: Vec<NobleId> = (0..NOBLES.len() as NobleId).collect();
        noble_ids.shuffle(&mut rng);
        noble_ids.truncate(n_players + 1);

        GameState {
            players: vec![Player::new(); n_players],
            bank,
            decks,
            display,
            nobles: noble_ids,
            current: 0,
            phase: Phase::Play,
            round: 0,
        }
    }

    pub fn current_player(&self) -> &Player {
        &self.players[self.current]
    }

    /// Per-color gem cost of `card_id` for `player` after bonuses, and the
    /// gold needed on top of the player's colored gems to cover it.
    pub fn payment_shortfall(&self, player: usize, card_id: CardId) -> ([u8; 5], u8) {
        let p = &self.players[player];
        let c = card(card_id);
        let mut cost = [0u8; 5];
        let mut gold_needed = 0u8;
        for i in 0..5 {
            cost[i] = c.cost[i].saturating_sub(p.bonuses[i]);
            gold_needed += cost[i].saturating_sub(p.tokens[i]);
        }
        (cost, gold_needed)
    }

    pub fn can_afford(&self, player: usize, card_id: CardId) -> bool {
        let (_, gold_needed) = self.payment_shortfall(player, card_id);
        gold_needed <= self.players[player].tokens[GOLD]
    }

    pub fn legal_actions(&self) -> Vec<Action> {
        let mut actions = Vec::new();
        match self.phase {
            Phase::GameOver => {}
            Phase::Discard => {
                let p = self.current_player();
                for g in 0..6 {
                    if p.tokens[g] > 0 {
                        actions.push(Action::Discard(g as u8));
                    }
                }
            }
            Phase::ChooseNoble => {
                for &n in &self.noble_candidates(self.current) {
                    actions.push(Action::ChooseNoble(n));
                }
            }
            Phase::Play => {
                let p = self.current_player();

                // Token takes.
                let available: Vec<Color> = Color::ALL
                    .into_iter()
                    .filter(|c| self.bank[c.idx()] > 0)
                    .collect();
                for i in 0..available.len() {
                    actions.push(Action::TakeDistinct(vec![available[i]]));
                    for j in (i + 1)..available.len() {
                        actions.push(Action::TakeDistinct(vec![available[i], available[j]]));
                        for k in (j + 1)..available.len() {
                            actions.push(Action::TakeDistinct(vec![
                                available[i],
                                available[j],
                                available[k],
                            ]));
                        }
                    }
                }
                for c in Color::ALL {
                    if self.bank[c.idx()] >= 4 {
                        actions.push(Action::TakeSame(c));
                    }
                }

                // Reserves.
                if p.reserved.len() < MAX_RESERVED {
                    for tier in 0..3u8 {
                        for slot in 0..DISPLAY_SLOTS as u8 {
                            if self.display[tier as usize][slot as usize].is_some() {
                                actions.push(Action::ReserveDisplay { tier, slot });
                            }
                        }
                        if !self.decks[tier as usize].is_empty() {
                            actions.push(Action::ReserveDeck { tier });
                        }
                    }
                }

                // Buys.
                for tier in 0..3u8 {
                    for slot in 0..DISPLAY_SLOTS as u8 {
                        if let Some(id) = self.display[tier as usize][slot as usize] {
                            if self.can_afford(self.current, id) {
                                actions.push(Action::BuyDisplay { tier, slot });
                            }
                        }
                    }
                }
                for (idx, &id) in p.reserved.iter().enumerate() {
                    if self.can_afford(self.current, id) {
                        actions.push(Action::BuyReserved { idx: idx as u8 });
                    }
                }

                if actions.is_empty() {
                    actions.push(Action::Pass);
                }
            }
        }
        actions
    }

    pub fn apply(&mut self, action: &Action) -> Result<(), RuleError> {
        match self.phase {
            Phase::GameOver => Err(RuleError::GameIsOver),
            Phase::Discard => match action {
                Action::Discard(g) => {
                    let g = *g as usize;
                    if g > GOLD || self.players[self.current].tokens[g] == 0 {
                        return Err(RuleError::NothingToDiscard);
                    }
                    self.players[self.current].tokens[g] -= 1;
                    self.bank[g] += 1;
                    if self.players[self.current].token_count() <= MAX_TOKENS_HELD {
                        self.finish_main_action();
                    }
                    Ok(())
                }
                _ => Err(RuleError::WrongPhase),
            },
            Phase::ChooseNoble => match action {
                Action::ChooseNoble(n) => {
                    if !self.noble_candidates(self.current).contains(n) {
                        return Err(RuleError::NobleNotEarned);
                    }
                    self.award_noble(*n);
                    self.advance_turn();
                    Ok(())
                }
                _ => Err(RuleError::WrongPhase),
            },
            Phase::Play => {
                match action {
                    Action::TakeDistinct(colors) => {
                        if colors.is_empty() || colors.len() > 3 {
                            return Err(RuleError::TooManyColors);
                        }
                        let mut seen = [false; 5];
                        for c in colors {
                            if seen[c.idx()] {
                                return Err(RuleError::NotDistinctColors);
                            }
                            seen[c.idx()] = true;
                            if self.bank[c.idx()] == 0 {
                                return Err(RuleError::EmptyBankPile);
                            }
                        }
                        for c in colors {
                            self.bank[c.idx()] -= 1;
                            self.players[self.current].tokens[c.idx()] += 1;
                        }
                    }
                    Action::TakeSame(c) => {
                        if self.bank[c.idx()] < 4 {
                            return Err(RuleError::NeedFourInBankToTakeTwo);
                        }
                        self.bank[c.idx()] -= 2;
                        self.players[self.current].tokens[c.idx()] += 2;
                    }
                    Action::ReserveDisplay { tier, slot } => {
                        if self.players[self.current].reserved.len() >= MAX_RESERVED {
                            return Err(RuleError::ReserveLimitReached);
                        }
                        let id = self.take_from_display(*tier, *slot)?;
                        self.players[self.current].reserved.push(id);
                        self.grant_gold();
                    }
                    Action::ReserveDeck { tier } => {
                        if self.players[self.current].reserved.len() >= MAX_RESERVED {
                            return Err(RuleError::ReserveLimitReached);
                        }
                        let id = self.decks[*tier as usize]
                            .pop()
                            .ok_or(RuleError::NoSuchCard)?;
                        self.players[self.current].reserved.push(id);
                        self.grant_gold();
                    }
                    Action::BuyDisplay { tier, slot } => {
                        let id = self.display[*tier as usize]
                            .get(*slot as usize)
                            .copied()
                            .flatten()
                            .ok_or(RuleError::NoSuchCard)?;
                        self.pay_for(id)?;
                        self.take_from_display(*tier, *slot)?;
                        self.gain_card(id);
                    }
                    Action::BuyReserved { idx } => {
                        let idx = *idx as usize;
                        let id = *self.players[self.current]
                            .reserved
                            .get(idx)
                            .ok_or(RuleError::NoSuchCard)?;
                        self.pay_for(id)?;
                        self.players[self.current].reserved.remove(idx);
                        self.gain_card(id);
                    }
                    Action::Pass => {
                        // Legal only as a last resort, so the "no legal moves"
                        // deadlock can't stall the game loop.
                        if self.legal_actions() != vec![Action::Pass] {
                            return Err(RuleError::OtherActionsAvailable);
                        }
                    }
                    Action::Discard(_) | Action::ChooseNoble(_) => {
                        return Err(RuleError::WrongPhase);
                    }
                }

                if self.current_player().token_count() > MAX_TOKENS_HELD {
                    self.phase = Phase::Discard;
                } else {
                    self.finish_main_action();
                }
                Ok(())
            }
        }
    }

    /// Winner indices (only meaningful once `phase == GameOver`): most points,
    /// ties broken by fewest development cards, remaining ties shared.
    pub fn winners(&self) -> Vec<usize> {
        let best = self
            .players
            .iter()
            .map(|p| (p.points as i32, -(p.owned.len() as i32)))
            .max()
            .unwrap();
        (0..self.players.len())
            .filter(|&i| {
                let p = &self.players[i];
                (p.points as i32, -(p.owned.len() as i32)) == best
            })
            .collect()
    }

    fn take_from_display(&mut self, tier: u8, slot: u8) -> Result<CardId, RuleError> {
        let (t, s) = (tier as usize, slot as usize);
        if t >= 3 || s >= DISPLAY_SLOTS {
            return Err(RuleError::NoSuchCard);
        }
        let id = self.display[t][s].take().ok_or(RuleError::NoSuchCard)?;
        self.display[t][s] = self.decks[t].pop();
        Ok(id)
    }

    fn grant_gold(&mut self) {
        if self.bank[GOLD] > 0 {
            self.bank[GOLD] -= 1;
            self.players[self.current].tokens[GOLD] += 1;
        }
    }

    /// Pay for a card with colored gems first and gold only for the
    /// shortfall. Payment choice is deterministic: spending gold while
    /// holding the matching gem is never modeled.
    fn pay_for(&mut self, card_id: CardId) -> Result<(), RuleError> {
        let (cost, gold_needed) = self.payment_shortfall(self.current, card_id);
        if gold_needed > self.players[self.current].tokens[GOLD] {
            return Err(RuleError::CannotAfford);
        }
        let p = &mut self.players[self.current];
        for i in 0..5 {
            let gems = cost[i].min(p.tokens[i]);
            p.tokens[i] -= gems;
            self.bank[i] += gems;
        }
        p.tokens[GOLD] -= gold_needed;
        self.bank[GOLD] += gold_needed;
        Ok(())
    }

    fn gain_card(&mut self, card_id: CardId) {
        let p = &mut self.players[self.current];
        let c = card(card_id);
        p.owned.push(card_id);
        p.bonuses[c.bonus.idx()] += 1;
        p.points += c.points;
    }

    fn noble_candidates(&self, player: usize) -> Vec<NobleId> {
        let p = &self.players[player];
        self.nobles
            .iter()
            .copied()
            .filter(|&n| {
                noble(n)
                    .req
                    .iter()
                    .zip(p.bonuses.iter())
                    .all(|(r, b)| b >= r)
            })
            .collect()
    }

    fn award_noble(&mut self, n: NobleId) {
        self.nobles.retain(|&x| x != n);
        let p = &mut self.players[self.current];
        p.nobles.push(n);
        p.points += noble(n).points;
    }

    /// Runs after the main action (and any forced discards): noble visit,
    /// then turn advance. At most one noble visits per turn; with several
    /// candidates the player chooses via a `ChooseNoble` action.
    fn finish_main_action(&mut self) {
        let candidates = self.noble_candidates(self.current);
        match candidates.len() {
            0 => self.advance_turn(),
            1 => {
                self.award_noble(candidates[0]);
                self.advance_turn();
            }
            _ => self.phase = Phase::ChooseNoble,
        }
    }

    fn advance_turn(&mut self) {
        if self.current + 1 == self.players.len() {
            // End of a full round: everyone has had equal turns, so the
            // 15-point end condition is checked only here.
            self.round += 1;
            if self.players.iter().any(|p| p.points >= WINNING_POINTS) {
                self.phase = Phase::GameOver;
                return;
            }
        }
        self.current = (self.current + 1) % self.players.len();
        self.phase = Phase::Play;
    }
}
