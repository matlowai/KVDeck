import unittest
import capture


class Capture(unittest.TestCase):
    def setUp(self):
        self.e = dict(messages=['private'], revisions=['a','b'],tools=['read'], template='chat',
                      positions=[0,1],tokens=[9,8],sampling={'seed':0})
        self.u = dict(prompt_tokens=2,completion_tokens=1,prompt_tokens_details={'cached_tokens':1})

    def row(self, arm='C'):
        return capture.capture(arm,arm+'1',self.e,self.u)

    def test_order(self):
        c=self.row()
        self.assertTrue(capture.matched(c,self.row('D')))
        self.e['revisions'].reverse()
        self.assertFalse(capture.matched(c,self.row('D')))

    def test_missing(self):
        c=self.row()
        self.u.pop('prompt_tokens_details')
        self.assertIsNone(self.row()['fresh'])
        self.assertFalse(capture.matched(c,self.row('D')))

    def test_invalid(self):
        for n in [-1,3,True]:
            self.u['prompt_tokens_details']['cached_tokens']=n
            with self.assertRaises(ValueError):
                self.row()

    def test_private(self):
        self.assertNotIn('private',str(self.row()))
