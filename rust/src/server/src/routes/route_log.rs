// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The route list logged when a server is built, like Python's `serve_http`.

use axum::Router;
use axum::routing::MethodRouter;
use tracing::info;

/// Methods a [`MethodRouter`] can serve, named as in its `Debug` output.
const METHODS: [&str; 9] = [
    "GET", "HEAD", "DELETE", "OPTIONS", "PATCH", "POST", "PUT", "TRACE", "CONNECT",
];

/// Methods `route` serves, without the `HEAD` that axum's `get` adds.
///
/// axum has no accessor for them, so this reads the fields that `MethodRouter`'s
/// `Debug` output prints as `None` when unset. A unit test pins that format.
fn served_methods<S>(route: &MethodRouter<S>) -> Vec<&'static str> {
    let debug = format!("{route:?}");
    let is_set = |method: &str| !debug.contains(&format!(" {}: None,", method.to_lowercase()));
    let has_get = is_set("GET");
    METHODS
        .into_iter()
        .filter(|&method| is_set(method) && !(has_get && method == "HEAD"))
        .collect()
}

/// A route registered on a [`LoggedRouter`].
struct LoggedRoute {
    path: String,
    methods: Vec<&'static str>,
    disabled: bool,
}

/// A [`Router`] that remembers its routes, because axum cannot list them.
pub(super) struct LoggedRouter<S = ()> {
    router: Router<S>,
    routes: Vec<LoggedRoute>,
}

impl<S: Clone + Send + Sync + 'static> LoggedRouter<S> {
    pub(super) fn new() -> Self {
        Self {
            router: Router::new(),
            routes: Vec::new(),
        }
    }

    pub(super) fn route(self, path: &str, method_router: MethodRouter<S>) -> Self {
        self.route_with(path, method_router, false)
    }

    /// Register a route that answers with an error until its feature is enabled.
    pub(super) fn disabled_route(self, path: &str, method_router: MethodRouter<S>) -> Self {
        self.route_with(path, method_router, true)
    }

    fn route_with(mut self, path: &str, method_router: MethodRouter<S>, disabled: bool) -> Self {
        self.routes.push(LoggedRoute {
            path: path.to_owned(),
            methods: served_methods(&method_router),
            disabled,
        });
        self.router = self.router.route(path, method_router);
        self
    }

    /// Log the routes and bind `state`.
    pub(super) fn with_state<S2>(self, state: S) -> Router<S2> {
        info!("Available routes are:");
        for LoggedRoute {
            path,
            methods,
            disabled,
        } in &self.routes
        {
            info!(
                "Route: {path}, Methods: {}{}",
                methods.join(", "),
                if *disabled { " (disabled)" } else { "" }
            );
        }
        self.router.with_state(state)
    }
}

#[cfg(test)]
mod tests {
    use axum::routing::{get, post};

    use super::*;

    async fn handler() {}

    #[test]
    fn served_methods_lists_the_registered_methods() {
        let methods = |route: MethodRouter| served_methods(&route);
        assert_eq!(methods(get(handler)), ["GET"]);
        assert_eq!(methods(post(handler)), ["POST"]);
        assert_eq!(methods(get(handler).post(handler)), ["GET", "POST"]);
    }
}
