```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	structure_plot_data(structure_plot_data)
	generate_plot_code(generate_plot_code)
	validate_plot_code(validate_plot_code)
	execute_plot_code(execute_plot_code)
	skip_plot(skip_plot)
	plot_failed(plot_failed)
	__end__([<p>__end__</p>]):::last
	__start__ --> structure_plot_data;
	execute_plot_code -. &nbsp;done&nbsp; .-> __end__;
	execute_plot_code -.-> generate_plot_code;
	execute_plot_code -.-> plot_failed;
	generate_plot_code --> validate_plot_code;
	structure_plot_data -.-> generate_plot_code;
	structure_plot_data -.-> skip_plot;
	validate_plot_code -.-> execute_plot_code;
	validate_plot_code -.-> generate_plot_code;
	validate_plot_code -.-> plot_failed;
	plot_failed --> __end__;
	skip_plot --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
