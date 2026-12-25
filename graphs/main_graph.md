```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	route_request(route_request)
	run_sql_agent(run_sql_agent)
	ask_user_to_plot(ask_user_to_plot)
	run_plot_agent(run_plot_agent)
	handle_general(handle_general)
	finalize_response(finalize_response)
	__end__([<p>__end__</p>]):::last
	__start__ --> route_request;
	ask_user_to_plot -.-> finalize_response;
	ask_user_to_plot -.-> run_plot_agent;
	route_request -.-> handle_general;
	route_request -.-> run_plot_agent;
	route_request -.-> run_sql_agent;
	run_plot_agent --> finalize_response;
	run_sql_agent -.-> ask_user_to_plot;
	run_sql_agent -.-> finalize_response;
	run_sql_agent -.-> run_plot_agent;
	finalize_response --> __end__;
	handle_general --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
