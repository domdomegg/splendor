//! WASM bindings: the full rules engine plus the ML state encoding, so a
//! browser can host games and drive a policy network with no backend at all.

use splendor_core::encode::{encode_state, index_to_action, legal_mask, NUM_ACTIONS};
use splendor_core::GameState;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmGame {
    state: GameState,
}

#[wasm_bindgen]
impl WasmGame {
    #[wasm_bindgen(constructor)]
    pub fn new(n_players: usize, seed: u64) -> Result<WasmGame, JsError> {
        if !(2..=4).contains(&n_players) {
            return Err(JsError::new("n_players must be 2-4"));
        }
        Ok(WasmGame { state: GameState::new(n_players, seed) })
    }

    /// Full game state as JSON (serde encoding of the Rust GameState).
    pub fn state_json(&self) -> String {
        serde_json::to_string(&self.state).unwrap()
    }

    pub fn legal_indices(&self) -> Vec<u32> {
        self.state
            .legal_actions()
            .iter()
            .map(|a| splendor_core::encode::action_to_index(a) as u32)
            .collect()
    }

    pub fn apply_index(&mut self, idx: u32) -> Result<(), JsError> {
        if idx as usize >= NUM_ACTIONS {
            return Err(JsError::new("action index out of range"));
        }
        self.state
            .apply(&index_to_action(idx as usize))
            .map_err(|e| JsError::new(&format!("illegal action: {e:?}")))
    }

    /// ML observation vector for the current player.
    pub fn encode(&self) -> Vec<f32> {
        encode_state(&self.state)
    }

    /// Legality mask (1 = legal) over the 77-action space.
    pub fn mask(&self) -> Vec<u8> {
        legal_mask(&self.state).iter().map(|&b| b as u8).collect()
    }

    pub fn current(&self) -> usize {
        self.state.current
    }

    pub fn phase(&self) -> String {
        format!("{:?}", self.state.phase)
    }

    pub fn round(&self) -> u32 {
        self.state.round
    }

    pub fn winners(&self) -> Vec<u32> {
        self.state.winners().iter().map(|&w| w as u32).collect()
    }
}

/// Static card and noble definitions as JSON, for rendering.
#[wasm_bindgen]
pub fn static_data_json() -> String {
    let cards: Vec<_> = splendor_core::CARDS
        .iter()
        .map(|c| {
            serde_json::json!({
                "tier": c.tier, "points": c.points,
                "bonus": c.bonus.idx(), "cost": c.cost,
            })
        })
        .collect();
    let nobles: Vec<_> = splendor_core::NOBLES
        .iter()
        .map(|n| serde_json::json!({ "points": n.points, "req": n.req }))
        .collect();
    serde_json::json!({ "cards": cards, "nobles": nobles }).to_string()
}
