```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	curate_user_question(curate_user_question)
	generate_sql_query(generate_sql_query)
	is_query_safe(is_query_safe)
	execute_sql_query(execute_sql_query)
	do_not_execute(do_not_execute)
	no_query(no_query)
	generate_final_answer(generate_final_answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> curate_user_question;
	curate_user_question --> generate_sql_query;
	execute_sql_query --> generate_final_answer;
	generate_sql_query --> is_query_safe;
	is_query_safe -.-> do_not_execute;
	is_query_safe -.-> execute_sql_query;
	is_query_safe -.-> no_query;
	do_not_execute --> __end__;
	generate_final_answer --> __end__;
	no_query --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
