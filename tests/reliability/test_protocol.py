#!/usr/bin/env python3
import json, os, subprocess, unittest, random
from pathlib import Path
EXE=Path(os.environ.get('DS41_PROTOCOL_TEST_BINARY',str(Path(__file__).with_name('protocol-server'))))
def run(mode,data,*extra):
 p=subprocess.run([str(EXE),mode,*map(str,extra)],input=data.encode() if isinstance(data,str) else data,capture_output=True,check=True)
 return p.stdout.decode()
def parse(data):return json.loads(run('parse',data))
def args(data):return json.loads(parse(data)[0]['function']['arguments'])
def param(name,value,string=True):return f'<｜DSML｜ parameter name="{name}" string="{str(string).lower()}">{value}</｜DSML｜ parameter>'
def block(body,name='synthetic_tool'):return f'<｜DSML｜ calls><｜DSML｜ invoke name="{name}">{body}</｜DSML｜ invoke></｜DSML｜ calls>'
def reasoning_with_tool():return '\x03planning ☃. '+block(param('question','old?'))+'\x02'
class Protocol(unittest.TestCase):
 def test_simple_string(self):self.assertEqual(args(block(param('question','What is 2+2?'))),{'question':'What is 2+2?'})
 def test_nested_json(self):
  data={'a':[1,True,None,{'b':'quote " slash \\ newline\n snow ☃'}]}
  self.assertEqual(args(block(param('payload',json.dumps(data),False))),{'payload':data})
 def test_string_escapes(self):
  data='quote " slash \\ newline\n 😀 ü'
  self.assertEqual(args(block(param('text',data))),{'text':data})
 def test_parallel_stream_nonstream_parity(self):
  text=block(param('a','one'),'tool_one')+block(param('b','2',False),'tool_two')
  normal=parse(text);stream=json.loads(run('stream-json',text))
  for i,entry in enumerate(stream):self.assertEqual(entry.pop('index'),i)
  self.assertEqual(normal,stream);self.assertEqual(len(normal),2)
 def test_no_arg_tool(self):self.assertEqual(args(block('')), {})
 def test_single_quote_parameter(self):self.assertEqual(args(block("<｜DSML｜ parameter name='question' string='true'>Hi</｜DSML｜ parameter>")),{'question':'Hi'})
 def test_space_around_attribute_equals(self):self.assertEqual(args(block('<｜DSML｜ parameter name = "question" string = "true">Hi</｜DSML｜ parameter>')),{'question':'Hi'})
 def test_gt_in_quoted_parameter_name(self):self.assertEqual(args(block(param('a>b','Hi'))),{'a>b':'Hi'})
 def test_truncated_parameter_rejected(self):self.assertEqual(parse('<｜DSML｜ calls><｜DSML｜ invoke name="f"><｜DSML｜ parameter name="text" string="true">partial'),[])
 def test_missing_invoke_close_rejected(self):self.assertEqual(parse('<｜DSML｜ calls><｜DSML｜ invoke name="f">'+param('text','ok')+'</｜DSML｜ calls>'),[])
 def test_unparsed_parameter_rejected(self):self.assertEqual(parse(block('<｜DSML｜ parameter string="true">lost</｜DSML｜ parameter>')),[])
 def test_json_body_not_silently_empty(self):self.assertEqual(parse(block('{"question":"Hi"}')),[])
 def test_duplicate_arguments_rejected(self):self.assertEqual(parse(block(param('a','first')+param('a','second'))),[])
 def test_invalid_nonstring_not_coerced(self):self.assertEqual(parse(block(param('payload','{"bad":',False))),[])
 def test_json_delimiter_inside_nested_string(self):
  data={'text':'literal </｜DSML｜ parameter> marker'}
  self.assertEqual(args(block(param('payload',json.dumps(data,ensure_ascii=False),False))),{'payload':data})
 def test_json_invoke_delimiter_inside_string(self):
  data={'text':'literal </｜DSML｜ invoke> marker'}
  self.assertEqual(args(block(param('payload',json.dumps(data,ensure_ascii=False),False))),{'payload':data})
 def test_json_validation(self):
  for bad in ['01','1.','-','1e','1e+','[1+2]','"\\q"','"\\uGGGG"','"\\u123"','"\\ud800"','"line\nraw"']:
   with self.subTest(bad=bad):
    try:result=json.loads(run('json',bad))
    except (UnicodeError,json.JSONDecodeError):self.fail('invalid JSON emitted')
    self.assertFalse(result['valid'])
 def test_json_surrogate_pair(self):self.assertEqual(json.loads(run('json','"\\ud83d\\ude00"'))['value'],'😀')
 def test_json_roundtrip(self):
  data={'s':'"\\\n☃','nested':[True,None,23,-4.5,{'a':'b'}]}
  self.assertEqual(json.loads(run('json',json.dumps(data)))['value'],data)
 def test_arguments_encode_decode_roundtrip(self):
  data={'s':'"\\\n☃','nested':[True,None,23,{'a':'b'}]}
  self.assertEqual(args(block(run('encode',json.dumps(data)))),data)
 def test_encoded_string_with_dsml_delimiter_roundtrip(self):
  data={'text':'literal </｜DSML｜ parameter> marker'}
  self.assertEqual(args(block(run('encode',json.dumps(data)))),data)
 def test_utf8_complete_prefix(self):
  for text in ['ä','雪','😀','abc😀']:
   raw=text.encode()
   for n in range(len(raw)+1):
    prefix=raw[:n]
    size=int(run('utf8',prefix))
    with self.subTest(text=text,n=n):
     prefix[:size].decode('utf8')
     self.assertEqual(size,len(prefix.decode('utf8',errors='ignore').encode()))
 def test_tool_result_content_preserved(self):
  req={'messages':[{'role':'user','content':'question'},{'role':'assistant','content':'','tool_calls':[{'id':'one','type':'function','function':{'name':'f','arguments':'{"a":1}'}}]},{'role':'tool','tool_call_id':'one','content':'ANSWER ü 😀'}]}
  output=run('prompt',json.dumps(req));self.assertIn('<tool_result>ANSWER ü 😀</tool_result>',output);self.assertIn('name="a" string="false">1</',output)
 def test_parallel_tool_result_order_bound_to_call_ids(self):
  calls=[{'id':i,'type':'function','function':{'name':n,'arguments':'{}'}} for i,n in [('one','first'),('two','second')]]
  req={'messages':[{'role':'user','content':'question'},{'role':'assistant','content':'','tool_calls':calls},{'role':'tool','tool_call_id':'two','content':'SECOND'},{'role':'tool','tool_call_id':'one','content':'FIRST'}]}
  output=run('prompt',json.dumps(req));self.assertLess(output.index('<tool_result>FIRST'),output.index('<tool_result>SECOND'))
 def test_duplicate_json_keys_rejected(self):self.assertEqual(parse(block(param('payload','{"a":1,"a":2}',False))),[])
 def test_stream_content_byte_splits(self):
  text='Hello ä 雪 😀 world'
  for step in range(1,12):
   result=json.loads(run('stream',text,step).splitlines()[-1])
   self.assertEqual(result['content'],text);self.assertEqual(''.join(result['fragments']),text)
 def test_stream_tool_byte_splits(self):
  text=block(param('text','ä 雪 😀'))
  for step in range(1,24):
   result=json.loads(run('stream',text,step).splitlines()[-1])
   self.assertEqual(result['content'],'');self.assertEqual(result['fragments'],[])
   self.assertEqual(json.loads(result['calls'][0]['function']['arguments']),{'text':'ä 雪 😀'})
 def test_stream_literal_calls_delimiter_in_json(self):
  value={'text':'literal </｜DSML｜ calls> marker'}
  text=block(param('payload',json.dumps(value,ensure_ascii=False),False))
  for step in range(1,14):
   result=json.loads(run('stream',text,step).splitlines()[-1])
   self.assertEqual(json.loads(result['calls'][0]['function']['arguments']),{'payload':value})
 def test_invalid_raw_utf8_json_rejected(self):
  for raw in [b'"\xc0\xaf"',b'"\xed\xa0\x80"',b'"\xf4\x90\x80\x80"',b'"\xf0\x9f"']:
   self.assertFalse(json.loads(run('json',raw))['valid'])
 def test_invalid_raw_utf8_argument_rejected(self):
  raw=block(param('text','SENTINEL')).encode().replace(b'SENTINEL',b'\xed\xa0\x80')
  self.assertEqual(json.loads(run('parse',raw)),[])
 def test_parallel_malformed_second_is_atomic(self):
  text='<｜DSML｜ calls><｜DSML｜ invoke name="first">'+param('a','one')+'</｜DSML｜ invoke><｜DSML｜ invoke name="second">'+param('payload','{bad',False)+'</｜DSML｜ invoke></｜DSML｜ calls>'
  self.assertEqual(parse(text),[])
 def test_seeded_nested_roundtrips(self):
  rng=random.Random(41017)
  leaves=[None,True,False,0,-4,3.25,'','snow 雪 😀','quote " slash \\', 'line\nnext','</｜DSML｜ parameter>','</｜DSML｜ calls>']
  def value(depth):
   if depth<=0 or rng.randrange(3)==0:return rng.choice(leaves)
   if rng.randrange(2):return [value(depth-1) for _ in range(rng.randrange(4))]
   return {'field_'+str(i):value(depth-1) for i in range(rng.randrange(4))}
  for i in range(80):
   data={'arg_'+str(n):value(3) for n in range(rng.randrange(1,5))}
   with self.subTest(case=i):self.assertEqual(args(block(run('encode',json.dumps(data)))),data)
 def test_stop_stream_matches_stored_answer(self):
  for step in range(1,14):
   value=json.loads(run('stream','abcSTOPtail',step,'STOP'))
   self.assertEqual(value['content'],'abc');self.assertEqual(''.join(value['fragments']),'abc')
 def test_partial_stop_at_eof_is_preserved(self):
  value=json.loads(run('stream','abcST',1,'STOP'))
  self.assertEqual(value['content'],'abcST');self.assertEqual(''.join(value['fragments']),'abcST')
 def test_unicode_stop_crosses_bytes(self):
  for step in range(1,9):
   value=json.loads(run('stream','text雪山tail',step,'雪山'))
   self.assertEqual(value['content'],'text');self.assertEqual(''.join(value['fragments']),'text')
 def test_late_invalid_dsml_is_explicit_error(self):
  text='I will check. '+block('<｜DSML｜ parameter string="true">lost</｜DSML｜ parameter>')
  value=json.loads(run('stream',text,1))
  self.assertEqual(value['error_code'],'inference_tool_protocol_error');self.assertEqual(value['finish_reason'],'error')
  self.assertEqual(''.join(value['fragments']),'I will check. ');self.assertEqual(value['calls'],[])
 def test_truncated_dsml_is_explicit_error(self):
  value=json.loads(run('stream','<｜DSML｜ calls><｜DSML｜ invoke name="f">',1))
  self.assertEqual(value['error_code'],'inference_tool_protocol_error');self.assertEqual(value['calls'],[])
 def test_incomplete_dsml_open_is_explicit_error(self):
  value=json.loads(run('stream','<｜DSML',1))
  self.assertEqual(value['error_code'],'inference_tool_protocol_error');self.assertEqual(value['fragments'],[])
 def test_invalid_terminal_utf8_is_explicit_error(self):
  for mode in ('stream','reasoning-stream'):
   value=json.loads(run(mode,b'valid \xf0\x9f',1))
   self.assertEqual(value['error_code'],'invalid_utf8');self.assertEqual(value['finish_reason'],'error')
   self.assertEqual(''.join(value['fragments']),'valid ')
 def test_invalid_midstream_utf8_never_emitted(self):
  for mode in ('stream','reasoning-stream'):
   for bad in [b'\xed\xa0\x80',b'\xc0\xaf',b'\xf4\x90\x80\x80',b'\xff']:
    value=json.loads(run(mode,b'valid '+bad+b'tail',1))
    self.assertEqual(value['error_code'],'invalid_utf8');self.assertEqual(''.join(value['fragments']),'valid ')
 def test_repetition_loop_is_not_length(self):
  value=json.loads(run('token-stream','a'*800,1000).splitlines()[-1])
  self.assertEqual(value['error_code'],'generation_loop');self.assertEqual(value['finish_reason'],'error')
 def test_real_max_tokens_remains_length(self):
  value=json.loads(run('token-stream','abcdefgh',5))
  self.assertEqual(value['error_code'],'');self.assertEqual(value['finish_reason'],'length');self.assertEqual(value['content'],'abcde')
 def test_truncated_tool_at_actual_cap_remains_length(self):
  value=json.loads(run('token-stream',block(param('text','hello')),35))
  self.assertEqual(value['error_code'],'');self.assertEqual(value['finish_reason'],'length');self.assertEqual(value['calls'],[])
 def test_error_transport_contract(self):
  for code in ['generation_loop','invalid_utf8','inference_tool_protocol_error','paired_verification_failed']:
   sse=run('error-sse',code)
   rows=[line[6:] for line in sse.splitlines() if line.startswith('data: ')]
   self.assertEqual(len(rows),2);self.assertEqual(rows[1],'[DONE]')
   error=json.loads(rows[0])['error'];self.assertEqual(error['code'],code)
   self.assertEqual(error['type'],'server_error' if code=='paired_verification_failed' else 'invalid_model_output')
   self.assertNotIn('choices',sse)
   raw=run('error-http',code);head,body=raw.split('\r\n\r\n',1)
   self.assertTrue(head.startswith('HTTP/1.1 502'));self.assertEqual(json.loads(body)['error'],error)
   result=json.loads(run('error-responses',code));self.assertEqual(result['status'],'failed');self.assertEqual(result['output'],[]);self.assertEqual(result['error'],error)
 def test_transport_cancel_and_nonstream_half_close(self):self.assertTrue(json.loads(run('transport-test',''))['passed'])
 def test_cancellation_stops_emission(self):
  value=json.loads(run('cancel-stream','abcdefgh',3))
  self.assertTrue(value['cancelled']);self.assertEqual(value['finish_reason'],'cancelled');self.assertEqual(''.join(value['fragments']),'abc');self.assertEqual(value['error_code'],'')
 def test_pre_cancel_emits_nothing(self):
  value=json.loads(run('cancel-stream','abcdefgh',0))
  self.assertTrue(value['cancelled']);self.assertEqual(value['fragments'],[])
 def test_special_token_at_cap_remains_length(self):
  for token in [b'\x02',b'\x03']:
   value=json.loads(run('token-stream',b'aa'+token,3))
   self.assertEqual(value['finish_reason'],'length');self.assertEqual(value['error_code'],'')
 def test_budget_truncated_marker_after_reasoning_tool(self):
  head=reasoning_with_tool()+'New answer. '
  for pipe in ('｜','|'):
   data=head+block(param('question','new?')).replace('｜',pipe)
   for cut in (f'<{pipe}DSML',f'<{pipe}DSML{pipe} ca',f'<{pipe}DSML{pipe} calls>'):
    with self.subTest(cut=cut):
     self.assertTrue(data.startswith(head+cut))
     value=json.loads(run('token-stream',data,len((head+cut).encode())))
     self.assertEqual(value['finish_reason'],'length');self.assertEqual(value['error_code'],'')
     self.assertEqual(value['calls'],[]);self.assertEqual(value['content'],'New answer. ')
 def test_budget_before_recognizable_marker_never_recovers_reasoning(self):
  # The final think token, ordinary prose and very short tag prefixes
  # must not turn a budget exit into a successful earlier invocation.
  for content in ('','Plain text','<','<|D','<｜DS'):
   with self.subTest(content=content):
    prefix=reasoning_with_tool()+content
    value=json.loads(run('token-stream',prefix+'more',len(prefix.encode())))
    self.assertEqual(value['finish_reason'],'length');self.assertEqual(value['error_code'],'')
    self.assertEqual(value['calls'],[]);self.assertEqual(value['content'],content)
 def test_truncated_utf8_after_reasoning_call_is_still_an_error(self):
  data=reasoning_with_tool().encode()+b'<\xef\xbd\x9cDSML\xef\xbd'
  value=json.loads(run('token-stream',data,len(data)))
  self.assertEqual(value['error_code'],'invalid_utf8');self.assertEqual(value['calls'],[])
 def test_uncapped_incomplete_marker_still_errors(self):
  value=json.loads(run('token-stream',reasoning_with_tool()+'Final answer <｜DSML'))
  self.assertEqual(value['error_code'],'inference_tool_protocol_error');self.assertEqual(value['finish_reason'],'error')
  self.assertEqual(value['calls'],[]);self.assertEqual(value['content'],'Final answer ')
 def test_complete_content_call_wins_over_reasoning_tool(self):
  data=reasoning_with_tool()+'New answer. '+block(param('question','new?'))
  value=json.loads(run('token-stream',data,len(data.encode())))
  self.assertEqual(value['error_code'],'');self.assertEqual(value['finish_reason'],'tool_calls')
  self.assertEqual(value['content'],'New answer. ');self.assertEqual(len(value['calls']),1)
  self.assertEqual(json.loads(value['calls'][0]['function']['arguments']),{'question':'new?'})
 def test_reasoning_tool_recovered_when_uncapped(self):
  value=json.loads(run('token-stream',reasoning_with_tool()+'All done. '))
  self.assertEqual(value['error_code'],'');self.assertEqual(value['finish_reason'],'tool_calls')
  self.assertEqual(len(value['calls']),1);self.assertEqual(json.loads(value['calls'][0]['function']['arguments']),{'question':'old?'})
  self.assertNotIn('DSML',value['reasoning'])
if __name__=='__main__':unittest.main(verbosity=2)
